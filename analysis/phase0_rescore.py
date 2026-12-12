#!/usr/bin/env python3
"""
Phase 0 RE-SCORE — apply ONE uniform lenient extractor to every cell.

Reads the three phase0_generations_*.jsonl (which store raw_output), re-scores
correctness with a single rule (last number in the output) applied identically
to all cells, and prints the locked-rule transfer matrix ALONGSIDE the current
(primary->fallback) numbers so you can see exactly what moved.

Correctness metric  -> uniform lenient extractor (format-agnostic, fair).
Access/format story -> failure taxonomy, kept separate.

Usage:  python phase0_rescore.py research
No regeneration / no GPU — pure recompute from saved text.
"""
import os, sys, re, json, glob, csv
from collections import Counter, defaultdict
import numpy as np

# ---- the ONE locked correctness rule: last number, normalized ----
NUM_RE = re.compile(r'-?\$?\d[\d,]*\.?\d*')
def _norm(s):
    s = s.replace("$", "").replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None

def last_number(text):
    for tok in reversed(NUM_RE.findall(text)):
        v = _norm(tok)
        if v is not None:
            return v
    return None

def is_correct(pred, gold):
    return pred is not None and gold is not None and abs(pred - gold) < 1e-4

# ---- failure taxonomy (format/access), independent of the score ----
LEAK_MARKERS = ["### Instruction", "### Response", "<|im_start|>", "<|im_end|>",
                "Below is an instruction"]
def is_degenerate(text):
    w = text.split()
    return len(w) >= 30 and len(set(w)) / len(w) < 0.25

def classify(text, finish_reason, gold, pred, question):
    if is_correct(pred, gold):
        return "CORRECT"
    if any(mk in text for mk in LEAK_MARKERS):
        return "LEAKAGE"
    if question and question.strip()[:40] and question.strip()[:40] in text:
        return "ECHO"
    if finish_reason == "length":
        return "TRUNCATED"
    if is_degenerate(text):
        return "DEGENERATE"
    if pred is None:
        return "NO_ANSWER"
    return "WRONG_ANSWER"

def boot_ci(bools, n=1000, seed=0):
    arr = np.asarray(bools, float)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    return tuple(np.percentile(arr[idx].mean(1), [2.5, 97.5]))

def load_questions():
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test")
        return [r["question"] for r in ds]
    except Exception as e:
        print(f"[warn] could not load GSM8K questions ({e}); ECHO detection disabled")
        return None

def main(folder):
    files = sorted(glob.glob(os.path.join(folder, "phase0_generations_*.jsonl")))
    assert files, f"no generations in {folder}"
    questions = load_questions()

    # (model,template) -> structures
    g_cur, g_lock = defaultdict(dict), defaultdict(dict)     # pid -> correct
    fails_lock = defaultdict(Counter)
    s_cur, s_lock = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))

    for fp in files:
        for line in open(fp):
            r = json.loads(line)
            key = (r["model"], r["template"])
            gold = r["gold"]
            q = questions[r["problem_id"]] if questions else None
            lock_pred = last_number(r["raw_output"])
            lock_ok = is_correct(lock_pred, gold)
            if r["mode"] == "greedy":
                g_cur[key][r["problem_id"]] = r["correct"]
                g_lock[key][r["problem_id"]] = lock_ok
                fails_lock[key][classify(r["raw_output"], r["finish_reason"], gold, lock_pred, q)] += 1
            else:
                s_cur[key][r["problem_id"]].append((r["correct"], r["extracted"], gold))
                s_lock[key][r["problem_id"]].append((lock_ok, lock_pred, gold))

    def cell_metrics(gmap, smap):
        gb = [gmap[p] for p in sorted(gmap)]
        pass8, maj8 = [], []
        for pid, lst in smap.items():
            gold = lst[0][2]
            pass8.append(any(ok for ok, _, _ in lst))
            valid = [pr for _, pr, _ in lst if pr is not None]
            maj8.append(bool(valid) and gold is not None and
                        abs(Counter(valid).most_common(1)[0][0] - gold) < 1e-4)
        return dict(greedy=np.mean(gb), gb=gb,
                    pass8=np.mean(pass8) if pass8 else float("nan"), pb=pass8,
                    maj8=np.mean(maj8) if maj8 else float("nan"))

    keys = sorted(g_cur)
    cur = {k: cell_metrics(g_cur[k], s_cur[k]) for k in keys}
    lock = {k: cell_metrics(g_lock[k], s_lock[k]) for k in keys}

    # ---- side-by-side greedy: current vs locked ----
    print("\n================ GREEDY: current (primary->fallback) vs LOCKED (uniform last-number) ================")
    print(f"  {'cell':22s} {'cur':>7s} {'locked':>7s} {'Δ':>7s}   {'locked 95% CI':>18s}")
    for k in keys:
        lo, hi = boot_ci(lock[k]["gb"])
        print(f"  {k[0]+' x '+k[1]:22s} {cur[k]['greedy']:7.3f} {lock[k]['greedy']:7.3f} "
              f"{lock[k]['greedy']-cur[k]['greedy']:+7.3f}   [{lo:.3f}, {hi:.3f}]")

    # ---- locked transfer-penalty matrix (M_math) ----
    print("\n================ LOCKED transfer-penalty matrix (M_math, greedy) ================")
    matched = lock[("M_math", "T_alpaca")]["greedy"]
    print(f"  matched (T_alpaca) = {matched:.3f}")
    print(f"  {'template':10s} {'greedy':>7s} {'penalty':>8s} {'retain':>8s} {'pass@8':>7s} {'access_gap':>10s}")
    for tn in ["T_alpaca", "T_chatml", "T_neutral"]:
        c = lock[("M_math", tn)]
        print(f"  {tn:10s} {c['greedy']:7.3f} {matched-c['greedy']:+8.3f} "
              f"{c['greedy']/matched:8.2%} {c['pass8']:7.3f} {c['pass8']-c['greedy']:+10.3f}")

    print("\n================ LOCKED base (M0) reference, greedy ================")
    for tn in ["T_alpaca", "T_chatml", "T_neutral"]:
        c = lock[("M0", tn)]
        print(f"  {tn:10s} greedy={c['greedy']:.3f}  pass@8={c['pass8']:.3f}")

    print("\n================ KEY COMPARISON: fair base vs fine-tuned (native template) ================")
    print(f"  base   M0     x T_chatml (native) greedy = {lock[('M0','T_chatml')]['greedy']:.3f}")
    print(f"  tuned  M_math x T_chatml (native) greedy = {lock[('M_math','T_chatml')]['greedy']:.3f}")
    print(f"  -> SFT marginal gain under native template = "
          f"{lock[('M_math','T_chatml')]['greedy']-lock[('M0','T_chatml')]['greedy']:+.3f}")

    print("\n================ LOCKED failure taxonomy ================")
    for k in keys:
        print(f"  {k[0]+' x '+k[1]:22s} {dict(fails_lock[k])}")

    # ---- write locked summary CSV ----
    fclasses = ["CORRECT","WRONG_ANSWER","NO_ANSWER","LEAKAGE","ECHO","TRUNCATED","DEGENERATE"]
    out = os.path.join(folder, "phase0_summary_LOCKED.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","template","greedy_locked","greedy_ci_lo","greedy_ci_hi",
                    "pass8_locked","maj8_locked","access_gap","greedy_current","delta"]
                   + [f"fail_{c}" for c in fclasses])
        for k in keys:
            lo, hi = boot_ci(lock[k]["gb"])
            w.writerow([k[0], k[1], f"{lock[k]['greedy']:.4f}", f"{lo:.4f}", f"{hi:.4f}",
                        f"{lock[k]['pass8']:.4f}", f"{lock[k]['maj8']:.4f}",
                        f"{lock[k]['pass8']-lock[k]['greedy']:.4f}",
                        f"{cur[k]['greedy']:.4f}", f"{lock[k]['greedy']-cur[k]['greedy']:+.4f}"]
                       + [fails_lock[k].get(c, 0) for c in fclasses])
    print(f"\nWrote {out}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
