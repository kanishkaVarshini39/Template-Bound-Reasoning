#!/usr/bin/env python3
"""
Phase 0 MERGE — combine the 3 template shards and print the final analysis.

Usage:
    put the three files in one folder:
        phase0_generations_T_alpaca.jsonl
        phase0_generations_T_chatml.jsonl
        phase0_generations_T_neutral.jsonl
    then:  python phase0_merge.py /path/to/folder

Prints:  transfer-penalty matrix, access-gap, failure composition, bootstrap CIs.
Writes:  phase0_summary_ALL.csv in the same folder.
"""
import os, sys, json, glob, csv
from collections import Counter, defaultdict
import numpy as np

BOOTSTRAP_N = 1000
FCLASSES = ["CORRECT","WRONG_ANSWER","NO_ANSWER","LEAKAGE","ECHO","TRUNCATED","DEGENERATE"]

def boot_ci(bools, n=BOOTSTRAP_N, seed=0):
    arr = np.asarray(bools, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    return tuple(np.percentile(arr[idx].mean(axis=1), [2.5, 97.5]))

def main(folder):
    files = sorted(glob.glob(os.path.join(folder, "phase0_generations_*.jsonl")))
    assert files, f"no phase0_generations_*.jsonl in {folder}"
    print("Merging:", [os.path.basename(f) for f in files])

    greedy = defaultdict(dict)                       # (model,template) -> {pid: correct}
    fails  = defaultdict(Counter)                    # (model,template) -> failure counts (greedy)
    paths  = defaultdict(Counter)                    # (model,template) -> extraction paths (greedy)
    samp   = defaultdict(lambda: defaultdict(list))  # (model,template) -> {pid: [(pred,gold,correct)]}

    for fp in files:
        with open(fp) as f:
            for line in f:
                r = json.loads(line)
                key = (r["model"], r["template"])
                if r["mode"] == "greedy":
                    greedy[key][r["problem_id"]] = r["correct"]
                    fails[key][r["failure_class"]] += 1
                    paths[key][r["extraction_path"]] += 1
                else:
                    samp[key][r["problem_id"]].append((r["extracted"], r["gold"], r["correct"]))

    cells = {}
    for key in greedy:
        g_bools = [greedy[key][p] for p in sorted(greedy[key])]
        pass8, maj8 = [], []
        for pid, lst in samp[key].items():
            gold = lst[0][1]
            pass8.append(any(c for (_, _, c) in lst))
            valid = [pr for (pr, _, _) in lst if pr is not None]
            maj8.append(bool(valid) and gold is not None and
                        abs(Counter(valid).most_common(1)[0][0] - gold) < 1e-4)
        cells[key] = dict(greedy=np.mean(g_bools), g_bools=g_bools,
                          pass8=np.mean(pass8) if pass8 else float("nan"), p_bools=pass8,
                          maj8=np.mean(maj8) if maj8 else float("nan"),
                          fails=dict(fails[key]), paths=dict(paths[key]))

    # ---- summary CSV ----
    out_csv = os.path.join(folder, "phase0_summary_ALL.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","template","greedy","greedy_ci_lo","greedy_ci_hi",
                    "pass8","pass8_ci_lo","pass8_ci_hi","maj8","access_gap","fallback_rate"]
                   + [f"fail_{c}" for c in FCLASSES])
        for (mk, tn), c in sorted(cells.items()):
            glo, ghi = boot_ci(c["g_bools"]); plo, phi = boot_ci(c["p_bools"])
            fb = c["paths"].get("fallback", 0) / max(sum(c["fails"].values()), 1)
            w.writerow([mk, tn, f"{c['greedy']:.4f}", f"{glo:.4f}", f"{ghi:.4f}",
                        f"{c['pass8']:.4f}", f"{plo:.4f}", f"{phi:.4f}", f"{c['maj8']:.4f}",
                        f"{c['pass8']-c['greedy']:.4f}", f"{fb:.4f}"]
                       + [c["fails"].get(cl, 0) for cl in FCLASSES])

    # ---- transfer-penalty matrix (M_math) ----
    print("\n============ TRANSFER-PENALTY MATRIX (M_math, greedy) ============")
    matched = cells[("M_math", "T_alpaca")]["greedy"]
    print(f"  matched (T_alpaca) greedy = {matched:.3f}\n")
    print(f"  {'template':10s} {'greedy':>7s} {'penalty':>8s} {'retain':>7s} "
          f"{'pass@8':>7s} {'access_gap':>10s} {'fallback':>8s}")
    for tn in ["T_alpaca", "T_chatml", "T_neutral"]:
        c = cells[("M_math", tn)]
        fb = c["paths"].get("fallback", 0) / max(sum(c["fails"].values()), 1)
        print(f"  {tn:10s} {c['greedy']:7.3f} {matched-c['greedy']:+8.3f} "
              f"{c['greedy']/matched:7.2%} {c['pass8']:7.3f} "
              f"{c['pass8']-c['greedy']:+10.3f} {fb:8.2%}")

    print("\n============ BASE (M0) reference, greedy ============")
    for tn in ["T_alpaca", "T_chatml", "T_neutral"]:
        print(f"  {tn:10s} greedy={cells[('M0', tn)]['greedy']:.3f}")

    print("\n============ FAILURE COMPOSITION (M_math) ============")
    for tn in ["T_alpaca", "T_chatml", "T_neutral"]:
        print(f"  {tn}: {cells[('M_math', tn)]['fails']}")

    print(f"\nWrote {out_csv}")
    print("\nH1 GREEN LIGHT if, vs matched: greedy drops, pass@8 holds, and the extra "
          "failures are NO_ANSWER/LEAKAGE/ECHO (access) not WRONG_ANSWER (capability).")

if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    main(folder)
