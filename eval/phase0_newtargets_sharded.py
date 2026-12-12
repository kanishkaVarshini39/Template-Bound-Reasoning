#!/usr/bin/env python3
"""
New-target eval (SHARDED) — deepen the "target failure-mode governs transfer" claim.

Evaluate ALL FOUR models (base + 3 adapters) on ONE NEW target template per GPU.
No new training — this is the training-free evidence-strengthening step.

RUN THREE COPIES (one per GPU / Kaggle notebook). Change ONLY TARGET_SHARD:
    copy 1 :  TARGET_SHARD = "T_novelhard"   (format-specific failure; abstraction test)
    copy 2 :  TARGET_SHARD = "T_bare"        (generic failure; universal-transfer test)
    copy 3 :  TARGET_SHARD = "T_competent"   (no failure; ceiling control)

After all 3 finish, collect phase0_newtargets_*.jsonl and analyse alongside the
original grid (same locked extraction + failure taxonomy).
"""
import os, re, json, gc, csv
from collections import Counter
import numpy as np
import torch

# ============================================================================
#  >>>>>>>>>>>>>>>>>>  CHANGE THIS ONE LINE PER GPU  <<<<<<<<<<<<<<<<<<<<<<<<<
# ============================================================================
TARGET_SHARD = "T_novelhard"    # T_novelhard | T_bare | T_competent
# ============================================================================

# ---- identical across the three copies -------------------------------------
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTERS = {   # model_key -> HF adapter id
    "M_math":         "ANONYMOUS/adapter-alpaca",
    "M_math_chatml":  "ANONYMOUS/adapter-chatml",
    "M_math_neutral": "ANONYMOUS/adapter-neutral",
}
MERGED_DIRS = {k: f"/kaggle/working/merged_{k}" for k in ADAPTERS}
OUT_DIR     = "/kaggle/working/phase0_newtargets"

MAX_NEW_TOKENS  = 512
SAMPLE_SUBSET_N = 500
SUBSET_SEED     = 0            # FROZEN — same 500 problems as the original grid
N_SAMPLES       = 8
SAMPLE_TEMP     = 0.8
SAMPLE_TOP_P    = 0.95
SAMPLE_SEED     = 1234
GPU_MEM_UTIL    = 0.90

os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================================
# NEW TARGET TEMPLATES (none of these are a training format)
# ============================================================================
def prompt_novelhard(q, tok):
    # instruction->response structure like Alpaca, but novel bracket markers
    return f"[INSTRUCTION]\n{q.strip()}\n[/INSTRUCTION]\n[RESPONSE]"
def prompt_bare(q, tok):
    # no scaffolding, no answer cue -> invites rambling (generic failure)
    return f"{q.strip()}"
def prompt_competent(q, tok):
    # clean plain-text role format the base should handle (ceiling)
    return f"User: {q.strip()}\nAssistant:"

TEMPLATES = {"T_novelhard": prompt_novelhard, "T_bare": prompt_bare, "T_competent": prompt_competent}
STOPS = {
    "T_novelhard": ["[INSTRUCTION]", "\n[INSTRUCTION]"],   # halt at a new problem; still capture leaked tags
    "T_bare":      ["\nQuestion:", "\nProblem:"],
    "T_competent": ["\nUser:", "<|im_end|>"],
}
assert TARGET_SHARD in TEMPLATES, f"bad TARGET_SHARD: {TARGET_SHARD}"

# ============================================================================
# EXTRACTION / GOLD / FAILURE TAXONOMY (locked-compatible; leak markers extended)
# ============================================================================
ANS_RE = re.compile(r'answer\s*is\s*:?\s*\$?(-?[0-9][0-9,]*\.?[0-9]*)', re.IGNORECASE)
NUM_RE = re.compile(r'-?\$?[0-9][0-9,]*\.?[0-9]*')
LEAK_MARKERS = ["###", "### Instruction", "### Response", "<|im_start|>", "<|im_end|>",
                "Below is an instruction",
                "[INSTRUCTION]", "[/INSTRUCTION]", "[RESPONSE]", "[/RESPONSE]"]

def _norm(s):
    s = s.replace("$", "").replace(",", "").rstrip(".")
    try: return float(s)
    except ValueError: return None

def extract(text):
    m = ANS_RE.search(text)
    if m:
        v = _norm(m.group(1))
        if v is not None: return v, "primary"
    for tok in reversed(NUM_RE.findall(text)):
        v = _norm(tok)
        if v is not None: return v, "fallback"
    return None, "none"

def parse_gold(a): return _norm(a.split("####")[-1].strip())

def is_degenerate(text):
    w = text.split()
    return len(w) >= 30 and len(set(w)) / len(w) < 0.25

def classify(text, finish_reason, gold, pred, question):
    if pred is not None and gold is not None and abs(pred - gold) < 1e-4: return "CORRECT"
    if any(mk in text for mk in LEAK_MARKERS): return "LEAKAGE"
    if question.strip()[:40] and question.strip()[:40] in text: return "ECHO"
    if finish_reason == "length": return "TRUNCATED"
    if is_degenerate(text): return "DEGENERATE"
    if pred is None: return "NO_ANSWER"
    return "WRONG_ANSWER"

# ============================================================================
# DATA / MERGE
# ============================================================================
def load_gsm8k():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [r["question"] for r in ds], [parse_gold(r["answer"]) for r in ds]

def frozen_subset(n, k, seed):
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n, size=min(k, n), replace=False).tolist())

def build_merged_all():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    for mkey, adapter in ADAPTERS.items():
        d = MERGED_DIRS[mkey]
        if os.path.exists(os.path.join(d, "config.json")):
            print(f"[merge] reuse {d}"); continue
        print(f"[merge] {mkey} <- {adapter}")
        tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16)
        merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
        os.makedirs(d, exist_ok=True)
        merged.save_pretrained(d); tok.save_pretrained(d)
        del base, merged, tok; gc.collect(); torch.cuda.empty_cache()

# ============================================================================
# GENERATION for ONE target template, all four models
# ============================================================================
def run_cell(llm, SamplingParams, model_key, tname, questions, gold, subset_idx, tok, writer):
    tfn, stops = TEMPLATES[tname], STOPS[tname]
    prompts = [tfn(q, tok) for q in questions]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, stop=stops))
    greedy, fails, paths = [], Counter(), Counter()
    for i, o in enumerate(outs):
        txt, fr = o.outputs[0].text, o.outputs[0].finish_reason
        pred, path = extract(txt)
        cls = classify(txt, fr, gold[i], pred, questions[i])
        greedy.append(cls == "CORRECT"); fails[cls] += 1; paths[path] += 1
        writer.write(json.dumps({"model": model_key, "template": tname, "mode": "greedy",
            "problem_id": i, "sample_idx": 0, "raw_output": txt, "finish_reason": fr,
            "extracted": pred, "extraction_path": path, "gold": gold[i],
            "correct": cls == "CORRECT", "failure_class": cls}) + "\n")

    sub_q, sub_g = [questions[i] for i in subset_idx], [gold[i] for i in subset_idx]
    sprompts = [tfn(q, tok) for q in sub_q]
    souts = llm.generate(sprompts, SamplingParams(n=N_SAMPLES, temperature=SAMPLE_TEMP,
        top_p=SAMPLE_TOP_P, max_tokens=MAX_NEW_TOKENS, stop=stops, seed=SAMPLE_SEED))
    pass8, maj8 = [], []
    for j, o in enumerate(souts):
        preds = []
        for k, comp in enumerate(o.outputs):
            txt = comp.text
            pred, path = extract(txt)
            cls = classify(txt, comp.finish_reason, sub_g[j], pred, sub_q[j])
            preds.append(pred)
            writer.write(json.dumps({"model": model_key, "template": tname, "mode": "sample",
                "problem_id": subset_idx[j], "sample_idx": k, "raw_output": txt,
                "finish_reason": comp.finish_reason, "extracted": pred, "extraction_path": path,
                "gold": sub_g[j], "correct": cls == "CORRECT", "failure_class": cls}) + "\n")
        pass8.append(any(p is not None and sub_g[j] is not None and abs(p - sub_g[j]) < 1e-4 for p in preds))
        valid = [p for p in preds if p is not None]
        maj8.append(bool(valid) and sub_g[j] is not None and
                    abs(Counter(valid).most_common(1)[0][0] - sub_g[j]) < 1e-4)
    print(f"  [{model_key:15s}|{tname}] greedy={np.mean(greedy):.3f} pass@8={np.mean(pass8):.3f} "
          f"maj@8={np.mean(maj8):.3f} fails={dict(fails)}")
    return dict(greedy=float(np.mean(greedy)), pass8=float(np.mean(pass8)),
                maj8=float(np.mean(maj8)), fails=dict(fails), paths=dict(paths))

def main():
    build_merged_all()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    questions, gold = load_gsm8k()
    subset_idx = frozen_subset(len(questions), SAMPLE_SUBSET_N, SUBSET_SEED)
    print(f"TARGET={TARGET_SHARD} | GSM8K={len(questions)} | subset={len(subset_idx)}")

    jsonl_path = os.path.join(OUT_DIR, f"phase0_newtargets_{TARGET_SHARD}.jsonl")
    rows = []
    models = [("M0", BASE_MODEL)] + [(k, MERGED_DIRS[k]) for k in ADAPTERS]
    with open(jsonl_path, "w") as writer:
        for mkey, mpath in models:
            print(f"\n===== vLLM load {mkey} ({mpath}) =====")
            llm = LLM(model=mpath, dtype="float16", max_model_len=2048,
                      gpu_memory_utilization=GPU_MEM_UTIL, enforce_eager=True)
            m = run_cell(llm, SamplingParams, mkey, TARGET_SHARD, questions, gold, subset_idx, tok, writer)
            rows.append((mkey, m))
            del llm; gc.collect(); torch.cuda.empty_cache()

    csv_path = os.path.join(OUT_DIR, f"phase0_newtargets_{TARGET_SHARD}.csv")
    fclasses = ["CORRECT","WRONG_ANSWER","NO_ANSWER","LEAKAGE","ECHO","TRUNCATED","DEGENERATE"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","template","greedy","pass8","maj8","access_gap","fallback_rate"]
                   + [f"fail_{c}" for c in fclasses])
        for mkey, m in rows:
            tot = sum(m["fails"].values()); fb = m["paths"].get("fallback", 0) / max(tot, 1)
            w.writerow([mkey, TARGET_SHARD, f"{m['greedy']:.4f}", f"{m['pass8']:.4f}", f"{m['maj8']:.4f}",
                        f"{m['pass8']-m['greedy']:.4f}", f"{fb:.4f}"] + [m["fails"].get(c, 0) for c in fclasses])

    # quick on-screen read of the base failure mode (classifies this target)
    base = dict(rows)["M0"]
    print(f"\n== BASE failure composition under {TARGET_SHARD} (this classifies the target's mode) ==")
    print(f"   {base['fails']}")
    print(f"\nWrote:\n  {jsonl_path}\n  {csv_path}")

if __name__ == "__main__":
    main()
