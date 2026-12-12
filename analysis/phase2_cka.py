#!/usr/bin/env python3
"""
Phase 2 / Experiment A — cross-template CKA.

Question: how template-invariant is each model's INTERNAL representation of the
same problem? For every model we take the last-prompt-token hidden state at each
layer under three templates, then measure linear CKA between templates per layer.

Prediction:
  M_math       (Alpaca-trained, behaviorally ROBUST) -> high CKA across templates (flat)
  M_math_chatml(ChatML-trained, behaviorally LOCKED) -> CKA(ChatML,Alpaca) DIPS (early/mid)
  M0           (base, template-SENSITIVE)            -> dips too

Headline figure: CKA(ChatML-rep, Alpaca-rep) vs layer, one line per model
(same template pair for all three, so the models are directly comparable).

Runs as HF forward passes (needs hidden states -> not vLLM). Forward-only, no
generation; fine on a single T4. Reuses phase0_subset_ids.json for identical problems.

Requires: transformers, peft, datasets, numpy, matplotlib, torch.
Usage:    python phase2_cka.py /path/to/folder_with_phase0_subset_ids.json
"""
import os, sys, json
import numpy as np
import torch

# ============================================================================
# CONFIG
# ============================================================================
BASE_MODEL      = "Qwen/Qwen2.5-1.5B-Instruct"
ALPACA_ADAPTER  = "ANONYMOUS/adapter-alpaca"
CHATML_ADAPTER  = "ANONYMOUS/adapter-chatml"
NEUTRAL_ADAPTER = "ANONYMOUS/adapter-neutral"
CHATML_SYSTEM   = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

# adapter per model key (M0 = base, no adapter)
ADAPTERS = {"M_math": ALPACA_ADAPTER, "M_math_chatml": CHATML_ADAPTER,
            "M_math_neutral": NEUTRAL_ADAPTER}
MODELS   = ["M0", "M_math", "M_math_chatml", "M_math_neutral"]

N_PROBE     = 200         
BATCH       = 16
MAX_LEN     = 1024
OUT_DIR     = "phase2_out"

# ============================================================================
# TEMPLATES (identical wrappers to Phase 0)
# ============================================================================
ALPACA_TEMPLATE = ("Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{q}\n\n### Response:")

def prompt_alpaca(q, tok):  return ALPACA_TEMPLATE.format(q=q.strip())
def prompt_neutral(q, tok): return f"Question: {q.strip()}\nAnswer:"
def prompt_chatml(q, tok):
    return tok.apply_chat_template(
        [{"role": "system", "content": CHATML_SYSTEM}, {"role": "user", "content": q.strip()}],
        tokenize=False, add_generation_prompt=True)

TEMPLATES = {"T_alpaca": prompt_alpaca, "T_chatml": prompt_chatml, "T_neutral": prompt_neutral}

# ============================================================================
# linear CKA
# ============================================================================
def linear_cka(X, Y):
    """X, Y: [n, d] (same n rows = same problems). Returns scalar in [0,1]."""
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    hsic = np.linalg.norm(Y.T @ X, ord="fro") ** 2
    nx   = np.linalg.norm(X.T @ X, ord="fro")
    ny   = np.linalg.norm(Y.T @ Y, ord="fro")
    return float(hsic / (nx * ny + 1e-12))

# ============================================================================
# activation extraction: last-prompt-token hidden state per layer
# ============================================================================
@torch.no_grad()
def get_activations(model, tok, prompts):
    """Returns dict layer_idx -> np.array [n, d] (last real token, per layer)."""
    tok.padding_side = "left"          # last token is always at position -1
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    per_layer = None
    for i in range(0, len(prompts), BATCH):
        chunk = prompts[i:i+BATCH]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=MAX_LEN).to(model.device)
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states                      # tuple: (n_layers+1) x [b, seq, d]
        if per_layer is None:
            per_layer = [[] for _ in range(len(hs))]
        for L, h in enumerate(hs):
            per_layer[L].append(h[:, -1, :].float().cpu().numpy())   # left-pad -> -1 is last real token
        del out, hs
    return {L: np.concatenate(chunks, 0) for L, chunks in enumerate(per_layer)}

def load_model(kind):
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16, device_map="cuda")
    if kind == "M0":
        return base
    from peft import PeftModel
    return PeftModel.from_pretrained(base, ADAPTERS[kind])

# ============================================================================
def main(folder="."):
    os.makedirs(OUT_DIR, exist_ok=True)
    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    subset = json.load(open(os.path.join(folder, "phase0_subset_ids.json")))[:N_PROBE]
    ds = load_dataset("openai/gsm8k", "main", split="test")
    questions = [ds[i]["question"] for i in subset]
    print(f"probing {len(questions)} problems")

    # acts[model][template] -> {layer: [n,d]}
    acts = {}
    for mkey in MODELS:
        print(f"\n=== {mkey} ===")
        model = load_model(mkey); model.eval()
        acts[mkey] = {}
        for tname, tfn in TEMPLATES.items():
            prompts = [tfn(q, tok) for q in questions]
            acts[mkey][tname] = get_activations(model, tok, prompts)
            print(f"  {tname}: extracted {len(acts[mkey][tname])} layers")
        del model
        import gc; gc.collect(); torch.cuda.empty_cache()

    n_layers = len(acts["M0"]["T_alpaca"])
    pairs = [("T_chatml", "T_alpaca"), ("T_chatml", "T_neutral"), ("T_alpaca", "T_neutral")]

    # ---- CSV: CKA per layer, per model, per template-pair ----
    csv_path = os.path.join(OUT_DIR, "cka_per_layer.csv")
    with open(csv_path, "w") as f:
        f.write("layer,model,pair,cka\n")
        for mkey in acts:
            for a, b in pairs:
                for L in range(n_layers):
                    c = linear_cka(acts[mkey][a][L], acts[mkey][b][L])
                    f.write(f"{L},{mkey},{a}|{b},{c:.4f}\n")
    print(f"\nWrote {csv_path}")

    # ---- headline: CKA(ChatML, Alpaca) per layer, one line per model ----
    print("\nCKA(ChatML-rep, Alpaca-rep) per layer  [higher = more template-invariant]")
    curves = {}
    for mkey in acts:
        curve = [linear_cka(acts[mkey]["T_chatml"][L], acts[mkey]["T_alpaca"][L]) for L in range(n_layers)]
        curves[mkey] = curve
        print(f"  {mkey:14s} mean={np.mean(curve):.3f}  min={np.min(curve):.3f} "
              f"(layer {int(np.argmin(curve))})")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        for mkey, curve in curves.items():
            plt.plot(range(n_layers), curve, marker=".", label=mkey)
        plt.xlabel("layer"); plt.ylabel("linear CKA (ChatML vs Alpaca)")
        plt.title("Cross-template representational similarity per layer")
        plt.ylim(0, 1.02); plt.grid(alpha=0.3); plt.legend()
        fig = os.path.join(OUT_DIR, "cka_chatml_vs_alpaca.png")
        plt.tight_layout(); plt.savefig(fig, dpi=140)
        print(f"Wrote {fig}")
    except Exception as e:
        print(f"[plot skipped] {e}")

    print("\nRead: if M_math stays HIGH while M_math_chatml (and M0) DIP — especially in "
          "early/mid layers — that localizes the template-lock to a representational break.")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
