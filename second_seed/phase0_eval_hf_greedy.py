#!/usr/bin/env python3
"""
Phase 0 eval — HF transformers GREEDY only (no vLLM).

Robust fallback for T4/Turing where vLLM-v1 falls back to FlexAttention and OOMs.
Uses plain transformers .generate() (greedy, batched) with PyTorch SDPA attention,
which is stable on T4. Reuses the EXACT extraction + failure taxonomy of the main
run, so the greedy accuracy and the LEAKAGE counts are directly comparable to the
paper's Table 1 / Table 2.

What it measures per (model, template): greedy accuracy + full failure taxonomy
(incl. LEAKAGE = the Alpaca format-specific failure). It does NOT compute pass@8 —
the second-seed robustness claim rests on greedy access + leakage, not pass@8.

HOW TO RUN (set the three knobs, then run):
    MODEL_TAG   — a label for the output files ("M0", "M_alpaca_s42", "M_alpaca_s123", ...)
    ADAPTER_ID  — HF repo of the adapter, or None for the base model
    TEMPLATES_TO_RUN — which templates to evaluate under

    For the robustness check, run each adapter under the Alpaca column at least:
        base:            MODEL_TAG="M0",            ADAPTER_ID=None
        seed-42 alpaca:  MODEL_TAG="M_alpaca_s42",  ADAPTER_ID="<you>/adapter-alpaca"
        seed-123 alpaca: MODEL_TAG="M_alpaca_s123", ADAPTER_ID="<you>/adapter-alpaca-seed123"
        ... and the same for chatml / neutral adapters.
    Running the seed-42 repos through THIS harness too gives a clean, same-tool
    seed-42 vs seed-123 comparison (no vLLM-vs-HF discrepancy).

Writes:  phase0_hf_out/phase0_hf_summary_<MODEL_TAG>.csv
         phase0_hf_out/phase0_hf_generations_<MODEL_TAG>.jsonl
"""

import os, re, json, csv
from collections import Counter
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================================
#  >>>>>>>>>>>>>>>>>>>>  EDIT THESE PER RUN  <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
# ============================================================================
MODEL_TAG   = "M_alpaca_s123"                       # label for output files
ADAPTER_ID  = "ANONYMOUS/adapter-alpaca-seed123"   # or None for base
TEMPLATES_TO_RUN = ["T_alpaca"]                     # subset of T_alpaca|T_chatml|T_neutral
# ============================================================================

BASE_MODEL     = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_DIR        = "/kaggle/working/phase0_hf_out"
MAX_NEW_TOKENS = 512
BATCH_SIZE     = 16            # drop to 8 if you still see OOM
ATTN_IMPL      = "sdpa"        # "sdpa" is fine on T4; use "eager" if sdpa errors
CHATML_SYSTEM  = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================================
# TEMPLATES  (identical to the main run)
# ============================================================================
ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{q}\n\n### Response:"
)
def prompt_alpaca(q, tok):  return ALPACA_TEMPLATE.format(q=q.strip())
def prompt_chatml(q, tok):
    msgs = [{"role": "system", "content": CHATML_SYSTEM},
            {"role": "user",   "content": q.strip()}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
def prompt_neutral(q, tok): return f"Question: {q.strip()}\nAnswer:"

TEMPLATES = {"T_alpaca": prompt_alpaca, "T_chatml": prompt_chatml, "T_neutral": prompt_neutral}
STOPS = {
    "T_alpaca":  ["### Instruction:", "\n### Instruction"],
    "T_chatml":  ["<|im_end|>"],
    "T_neutral": ["\nQuestion:", "\nQ:"],
}

# ============================================================================
# EXTRACTION / GOLD / FAILURE TAXONOMY  (identical to the main run)
# ============================================================================
ANS_RE = re.compile(r'answer\s*is\s*:?\s*\$?(-?[0-9][0-9,]*\.?[0-9]*)', re.IGNORECASE)
NUM_RE = re.compile(r'-?\$?[0-9][0-9,]*\.?[0-9]*')
LEAK_MARKERS = ["### Instruction", "### Response", "<|im_start|>", "<|im_end|>",
                "Below is an instruction"]

def _norm(s):
    s = s.replace("$", "").replace(",", "").rstrip(".")
    try:    return float(s)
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

def parse_gold(answer_field): return _norm(answer_field.split("####")[-1].strip())
def is_degenerate(text):
    w = text.split()
    return len(w) >= 30 and len(set(w)) / len(w) < 0.25

def classify(text, finish_reason, gold, pred, question):
    if pred is not None and gold is not None and abs(pred - gold) < 1e-4: return "CORRECT"
    if any(mk in text for mk in LEAK_MARKERS):                            return "LEAKAGE"
    if question.strip()[:40] and question.strip()[:40] in text:          return "ECHO"
    if finish_reason == "length":                                        return "TRUNCATED"
    if is_degenerate(text):                                              return "DEGENERATE"
    if pred is None:                                                     return "NO_ANSWER"
    return "WRONG_ANSWER"

def truncate_at_stop(text, stops):
    cut = len(text)
    for s in stops:
        i = text.find(s)
        if i != -1: cut = min(cut, i)
    return text[:cut]

# ============================================================================
# DATA / MODEL
# ============================================================================
def load_gsm8k():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [r["question"] for r in ds], [parse_gold(r["answer"]) for r in ds]

def load_model():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token, tok.pad_token_id = tok.eos_token, tok.eos_token_id
    tok.padding_side = "left"                       # decoder-only batched generation
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16, attn_implementation=ATTN_IMPL,
    ).to("cuda")
    if ADAPTER_ID:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER_ID)   # keep adapter attached
        print(f"[model] {MODEL_TAG}: base + adapter {ADAPTER_ID}")
    else:
        print(f"[model] {MODEL_TAG}: base only")
    model.eval()
    return model, tok

# ============================================================================
# GREEDY GENERATION for ONE template
# ============================================================================
@torch.no_grad()
def run_cell(model, tok, tname, questions, gold, writer):
    tfn, stops = TEMPLATES[tname], STOPS[tname]
    prompts = [tfn(q, tok) for q in questions]
    greedy, fails, paths = [], Counter(), Counter()

    for b in range(0, len(prompts), BATCH_SIZE):
        chunk_p = prompts[b:b + BATCH_SIZE]
        enc = tok(chunk_p, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to("cuda")
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                             use_cache=True)
        gen = out[:, enc["input_ids"].shape[1]:]                 # only new tokens
        for j in range(gen.shape[0]):
            i = b + j
            ids = gen[j]
            has_eos = bool((ids == tok.eos_token_id).any().item())
            finish = "length" if (not has_eos and ids.shape[0] >= MAX_NEW_TOKENS) else "stop"
            raw = tok.decode(ids, skip_special_tokens=True)
            txt = truncate_at_stop(raw, stops)                   # match vLLM stop behaviour
            pred, path = extract(txt)
            cls = classify(txt, finish, gold[i], pred, questions[i])
            greedy.append(cls == "CORRECT"); fails[cls] += 1; paths[path] += 1
            writer.write(json.dumps({"model": MODEL_TAG, "template": tname, "mode": "greedy",
                "problem_id": i, "raw_output": txt, "finish_reason": finish,
                "extracted": pred, "extraction_path": path, "gold": gold[i],
                "correct": cls == "CORRECT", "failure_class": cls}) + "\n")
        if (b // BATCH_SIZE) % 10 == 0:
            print(f"  [{MODEL_TAG}|{tname}] {b + gen.shape[0]:4d}/{len(prompts)} ...")

    acc = sum(greedy) / len(greedy)
    print(f"  [{MODEL_TAG} | {tname}] greedy={acc:.3f} fails={dict(fails)}")
    return acc, dict(fails), dict(paths)

def main():
    model, tok = load_model()
    questions, gold = load_gsm8k()
    print(f"MODEL_TAG={MODEL_TAG} | GSM8K={len(questions)} | templates={TEMPLATES_TO_RUN}")

    jsonl_path = os.path.join(OUT_DIR, f"phase0_hf_generations_{MODEL_TAG}.jsonl")
    csv_path   = os.path.join(OUT_DIR, f"phase0_hf_summary_{MODEL_TAG}.csv")
    fclasses = ["CORRECT","WRONG_ANSWER","NO_ANSWER","LEAKAGE","ECHO","TRUNCATED","DEGENERATE"]

    with open(jsonl_path, "w") as writer, open(csv_path, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["model","template","greedy","fallback_rate"] + [f"fail_{c}" for c in fclasses])
        for tname in TEMPLATES_TO_RUN:
            assert tname in TEMPLATES, f"bad template: {tname}"
            acc, fails, paths = run_cell(model, tok, tname, questions, gold, writer)
            tot = sum(fails.values())
            fb = paths.get("fallback", 0) / max(tot, 1)
            w.writerow([MODEL_TAG, tname, f"{acc:.4f}", f"{fb:.4f}"]
                       + [fails.get(c, 0) for c in fclasses])

    print(f"\nWrote:\n  {jsonl_path}\n  {csv_path}")

if __name__ == "__main__":
    main()
