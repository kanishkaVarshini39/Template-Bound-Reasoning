#!/usr/bin/env python3
"""
Phase 0 (SHARDED) — one template per GPU/notebook, both models.

RUN THREE COPIES OF THIS FILE 
Change ONLY the TEMPLATE_SHARD line below in each copy:
    copy 1 :  TEMPLATE_SHARD = "T_alpaca"
    copy 2 :  TEMPLATE_SHARD = "T_chatml"
    copy 3 :  TEMPLATE_SHARD = "T_neutral"

Each copy evaluates {M0 base, M_math} for its one template and writes:
    phase0_out/phase0_generations_<TEMPLATE_SHARD>.jsonl
    phase0_out/phase0_summary_<TEMPLATE_SHARD>.csv
    phase0_out/phase0_subset_ids.json         

After all 3 finish, download the three JSONL files and run phase0_merge.py
to get the transfer-penalty matrix + access-gap + failure composition.
"""

import os, re, json, gc, csv
from collections import Counter
import numpy as np
import torch

# ============================================================================
#  >>>>>>>>>>>>>>>>>>>>  CHANGE THIS ONE LINE PER GPU  <<<<<<<<<<<<<<<<<<<<<<<
# ============================================================================
TEMPLATE_SHARD = "T_alpaca"      # T_alpaca | T_chatml | T_neutral
# ============================================================================

# ---- everything below is IDENTICAL across the three copies -----------------
BASE_MODEL   = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_ID   = "ANONYMOUS/adapter-alpaca"
MERGED_DIR   = "/kaggle/working/merged_math"
OUT_DIR      = "/kaggle/working/phase0_out"

CHATML_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

MAX_NEW_TOKENS   = 512
SAMPLE_SUBSET_N  = 500
SUBSET_SEED      = 0           
N_SAMPLES        = 8
SAMPLE_TEMP      = 0.8
SAMPLE_TOP_P     = 0.95
SAMPLE_SEED      = 1234
GPU_MEM_UTIL     = 0.90

os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================================
# TEMPLATES
# ============================================================================
ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{q}\n\n### Response:"
)

def prompt_alpaca(q, tok):
    return ALPACA_TEMPLATE.format(q=q.strip())

def prompt_chatml(q, tok):
    msgs = [{"role": "system", "content": CHATML_SYSTEM},
            {"role": "user",   "content": q.strip()}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def prompt_neutral(q, tok):
    return f"Question: {q.strip()}\nAnswer:"

TEMPLATES = {"T_alpaca": prompt_alpaca, "T_chatml": prompt_chatml, "T_neutral": prompt_neutral}
STOPS = {
    "T_alpaca":  ["### Instruction:", "\n### Instruction"],
    "T_chatml":  ["<|im_end|>"],
    "T_neutral": ["\nQuestion:", "\nQ:"],
}
assert TEMPLATE_SHARD in TEMPLATES, f"bad TEMPLATE_SHARD: {TEMPLATE_SHARD}"

# ============================================================================
# EXTRACTION / GOLD / FAILURE TAXONOMY
# ============================================================================
ANS_RE = re.compile(r'answer\s*is\s*:?\s*\$?(-?[0-9][0-9,]*\.?[0-9]*)', re.IGNORECASE)
NUM_RE = re.compile(r'-?\$?[0-9][0-9,]*\.?[0-9]*')
LEAK_MARKERS = ["### Instruction", "### Response", "<|im_start|>", "<|im_end|>",
                "Below is an instruction"]

def _norm(s):
    s = s.replace("$", "").replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None

def extract(text):
    m = ANS_RE.search(text)
    if m:
        v = _norm(m.group(1))
        if v is not None:
            return v, "primary"
    for tok in reversed(NUM_RE.findall(text)):
        v = _norm(tok)
        if v is not None:
            return v, "fallback"
    return None, "none"

def parse_gold(answer_field):
    return _norm(answer_field.split("####")[-1].strip())

def is_degenerate(text):
    w = text.split()
    return len(w) >= 30 and len(set(w)) / len(w) < 0.25

def classify(text, finish_reason, gold, pred, question):
    if pred is not None and gold is not None and abs(pred - gold) < 1e-4:
        return "CORRECT"
    if any(mk in text for mk in LEAK_MARKERS):
        return "LEAKAGE"
    if question.strip()[:40] and question.strip()[:40] in text:
        return "ECHO"
    if finish_reason == "length":
        return "TRUNCATED"
    if is_degenerate(text):
        return "DEGENERATE"
    if pred is None:
        return "NO_ANSWER"
    return "WRONG_ANSWER"

# ============================================================================
# DATA / MERGE
# ============================================================================
def load_gsm8k():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [r["question"] for r in ds], [parse_gold(r["answer"]) for r in ds]

def frozen_subset(n_total, k, seed):
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n_total, size=min(k, n_total), replace=False).tolist())

def build_merged_model():
    if os.path.exists(os.path.join(MERGED_DIR, "config.json")):
        print(f"[merge] reusing {MERGED_DIR}"); return
    print("[merge] merging adapter into base weights (CPU) ...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, ADAPTER_ID).merge_and_unload()
    os.makedirs(MERGED_DIR, exist_ok=True)
    merged.save_pretrained(MERGED_DIR); tok.save_pretrained(MERGED_DIR)
    del base, merged, tok; gc.collect(); torch.cuda.empty_cache()
    print(f"[merge] saved -> {MERGED_DIR}")

# ============================================================================
# GENERATION for ONE template, both models
# ============================================================================
def run_cell(llm, SamplingParams, model_key, tname, questions, gold, subset_idx, tok, writer):
    tfn, stops = TEMPLATES[tname], STOPS[tname]

    # greedy (pass@1) on FULL set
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

    # sampling (pass@8 / maj@8) on FIXED SUBSET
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

    print(f"  [{model_key} | {tname}] greedy={np.mean(greedy):.3f} "
          f"pass@8={np.mean(pass8):.3f} maj@8={np.mean(maj8):.3f} fails={dict(fails)}")
    return dict(greedy=float(np.mean(greedy)), pass8=float(np.mean(pass8)),
                maj8=float(np.mean(maj8)), fails=dict(fails), paths=dict(paths))

def main():
    build_merged_model()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    questions, gold = load_gsm8k()
    subset_idx = frozen_subset(len(questions), SAMPLE_SUBSET_N, SUBSET_SEED)
    with open(os.path.join(OUT_DIR, "phase0_subset_ids.json"), "w") as f:
        json.dump(subset_idx, f)
    print(f"SHARD={TEMPLATE_SHARD} | GSM8K={len(questions)} | subset={len(subset_idx)}")

    jsonl_path = os.path.join(OUT_DIR, f"phase0_generations_{TEMPLATE_SHARD}.jsonl")
    rows = []
    with open(jsonl_path, "w") as writer:
        for mkey, mpath in [("M0", BASE_MODEL), ("M_math", MERGED_DIR)]:
            print(f"\n===== vLLM load {mkey} ({mpath}) =====")
            llm = LLM(model=mpath, dtype="float16", max_model_len=2048,
                      gpu_memory_utilization=GPU_MEM_UTIL, enforce_eager=True)
            m = run_cell(llm, SamplingParams, mkey, TEMPLATE_SHARD,
                         questions, gold, subset_idx, tok, writer)
            rows.append((mkey, m))
            del llm; gc.collect(); torch.cuda.empty_cache()

    csv_path = os.path.join(OUT_DIR, f"phase0_summary_{TEMPLATE_SHARD}.csv")
    fclasses = ["CORRECT","WRONG_ANSWER","NO_ANSWER","LEAKAGE","ECHO","TRUNCATED","DEGENERATE"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","template","greedy","pass8","maj8","access_gap","fallback_rate"]
                   + [f"fail_{c}" for c in fclasses])
        for mkey, m in rows:
            tot = sum(m["fails"].values())
            fb = m["paths"].get("fallback", 0) / max(tot, 1)
            w.writerow([mkey, TEMPLATE_SHARD, f"{m['greedy']:.4f}", f"{m['pass8']:.4f}",
                        f"{m['maj8']:.4f}", f"{m['pass8']-m['greedy']:.4f}", f"{fb:.4f}"]
                       + [m["fails"].get(c, 0) for c in fclasses])
    print(f"\nWrote:\n  {jsonl_path}\n  {csv_path}\n"
          f"Collect all 3 shards' *_generations_*.jsonl and run phase0_merge.py")

if __name__ == "__main__":
    main()
