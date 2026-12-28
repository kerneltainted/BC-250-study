#!/usr/bin/env python3
"""llama.cpp software A/B (paper §14.3): S67 runtime flags (Max sustained, b12111) and S68 builds (b4400 vs b12111 on
Stock-community and Max sustained). n = 10 per cell, randomized.

Usage: f8_llama_sw.py
Input: data/raw/S67-*/results.csv, data/raw/S68-*/results.csv (valido == true; llama_pp512_tok_s, llama_tg128_tok_s).
Per comparison: medians, delta %, bootstrap 95 % CI of the delta (common.compare_two), exact two-sided Mann-Whitney p,
Holm adjustment within each session.
Outputs: data/processed/F8_llama_sw.csv
"""
import glob
import os
import sys

import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW, compare_two, holm  # noqa: E402

METRICS = ["llama_pp512_tok_s", "llama_tg128_tok_s"]


def load(prefix):
    r = pd.read_csv(glob.glob(os.path.join(RAW, prefix + "-*", "results.csv"))[0])
    return r[(r["valido"].astype(str).str.lower() == "true") & r["metrica"].isin(METRICS)].copy()


def comp(session, group, ref, x, rows):
    for m in METRICS:
        a = ref[ref["metrica"] == m]["valore"].values
        b = x[x["metrica"] == m]["valore"].values
        c = compare_two(a, b)
        rows.append({"session": session, "group": group, "metric": m, "n_ref": len(a), "n": len(b),
                     "median_ref": pd.Series(a).median(), "median": pd.Series(b).median(),
                     "delta_pct": 100 * (pd.Series(b).median() / pd.Series(a).median() - 1),
                     "ci": str({k: v for k, v in c.items() if "ci" in k}),
                     "p_exact": mannwhitneyu(a, b, method="exact").pvalue})


def main():
    rows = []
    s67 = load("S67")
    ref = s67[s67["livello"] == "fa_auto"]
    for lv in ("fa_on", "fa_off", "ub256", "ub128"):
        comp("S67", f"{lv} vs fa_auto", ref, s67[s67["livello"] == lv], rows)
    s68 = load("S68")
    s68["prof"] = s68["run_id"].str.split("-").str[1]
    for prof, g in s68.groupby("prof"):
        comp("S68", f"b4400 vs b12111 ({'Stock-community' if prof == 'base' else 'Max sustained'})",
             g[g["livello"] == "b12111"], g[g["livello"] == "b4400"], rows)
    t = pd.DataFrame(rows)
    t["p_holm"] = 0.0
    for s, g in t.groupby("session"):
        t.loc[g.index, "p_holm"] = holm(g["p_exact"].values)
    os.makedirs(PROC, exist_ok=True)
    t.to_csv(os.path.join(PROC, "F8_llama_sw.csv"), index=False)
    print(t.drop(columns="ci").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
