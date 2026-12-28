#!/usr/bin/env python3
"""Phase 2.5 — 8c/16t vs 6c/12t at STOCK CPU settings, ACROSS sessions (the core mask cannot change within a boot).

Usage: f2k_8cbase.py SESSION_8C [SESSION_6C=S33-F2j-cpumeas] [SOAK_6C=S36-F2j-cpusoak]
6c reference: S33 base cells (n=10) and S36 base soak (900 s); 8c: SESSION_8C (plans/F2k-8cbase.json).
Same harness, GPU governor stopped in all three, CPU 3500 MHz stock. Drift anchor between sessions: matrixprod 1
thread (core-count independent): its 8c/6c ratio is reported first; effects larger than the anchor's CI only.
Pairs: same thread count (mp_1t, 12t matrixprod, sysbench 6t, STREAM 6t) and all-core (12t -> 16t, sysbench 6 -> 8
physical cores, STREAM 6 -> 8 threads, 7z all). Ratio of medians, bootstrap 95 % CI, MWU, Holm over the primary pairs.
Outputs: data/processed/F2k_8cbase_table.csv, plots/F2k_8cbase_effects.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PRACTICAL_PCT, caller, compare_two, footer, holm, load_results, PROC, save, summarize  # noqa: E402

# (label, 6c parametro, 8c parametro, metric, kind)
PAIRS = [("matrixprod 1t (drift anchor)", "cpu_mp_1t", "cpu_mp_1t", "cpu_bogo_ops_s", "same"),
         ("matrixprod 12t", "cpu_mp_all", "cpu_mp_12t", "cpu_bogo_ops_s", "same"),
         ("sysbench 6t", "sysbench_6t", "sysbench_6t", "sysbench_cpu_events_s", "same"),
         ("STREAM triad 6t", "stream_6t", "stream_6t", "stream_triad_MBps", "same"),
         ("matrixprod all (12t -> 16t)", "cpu_mp_all", "cpu_mp_all", "cpu_bogo_ops_s", "all"),
         ("sysbench all cores (6t -> 8t)", "sysbench_6t", "sysbench_8t", "sysbench_cpu_events_s", "all"),
         ("7z all threads (12 -> 16)", "7z_all", "7z_all", "7z_total_mips", "all"),
         ("STREAM triad (6t -> 8t)", "stream_6t", "stream_8t", "stream_triad_MBps", "all")]


def main():
    me = caller()
    s8 = sys.argv[1]
    s6 = sys.argv[2] if len(sys.argv) > 2 else "S33-F2j-cpumeas"
    d6, p6 = load_results(s6)
    d8, p8 = load_results(s8)
    d6, d8 = d6[d6.valido & (d6.livello == "base")], d8[d8.valido & (d8.livello == "base8c")]
    rows = []
    for lab, a, b, m, kind in PAIRS:
        x6 = d6[(d6.parametro == a) & (d6.metrica == m)].valore
        x8 = d8[(d8.parametro == b) & (d8.metrica == m)].valore
        if len(x6) and len(x8):
            rows.append({"pair": lab, "kind": kind, "metrica": m, "n6": len(x6), "n8": len(x8),
                         "median_6c": x6.median(), "median_8c": x8.median(), **summarize(x8),
                         **compare_two(x6, x8)})
    tab = pd.DataFrame(rows)
    test = ~tab.pair.str.contains("anchor")
    tab.loc[test, "p_holm"] = holm(tab.loc[test, "p_mwu"].to_numpy())
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F2k_8cbase_table.csv"), index=False)
    with pd.option_context("display.width", 220):
        print(tab[["pair", "n6", "n8", "median_6c", "median_8c", "delta_pct", "delta_ci_lo", "delta_ci_hi",
                   "p_mwu", "p_holm"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    fig, ax = plt.subplots(figsize=(9, 0.55 * len(tab) + 2))
    ax.axvspan(-PRACTICAL_PCT, PRACTICAL_PCT, color="0.93", zorder=0)
    ax.axvline(0, color="0.5", lw=0.8)
    ideal = 100 * (8 / 6 - 1)
    ax.axvline(ideal, color="#55A868", lw=0.8, ls="--")
    ax.text(ideal, -0.45, "8/6 cores = +33 % ", color="#55A868", fontsize=7, ha="right")
    for i, r in tab.reset_index(drop=True).iterrows():
        y = len(tab) - 1 - i
        col = "0.4" if r.kind == "same" else "#4C72B0"
        ax.errorbar(r.delta_pct, y, xerr=[[r.delta_pct - r.delta_ci_lo], [r.delta_ci_hi - r.delta_pct]],
                    fmt="o", color=col, ms=5, capsize=2, mfc=col if (r.get("p_holm", 1) < 0.05) else "white")
    ax.set_yticks(range(len(tab)), list(tab.pair[::-1]), fontsize=8)
    ax.set_ylabel("benchmark and thread count compared")
    ax.errorbar([], [], fmt="o", color="0.4", label="same thread count on 6c and 8c (cache / topology effect)")
    ax.errorbar([], [], fmt="o", color="#4C72B0", label="all cores: 12 threads on 6c vs 16 threads on 8c")
    ax.errorbar([], [], fmt="o", color="0.4", mfc="white", label="hollow marker: not significant (Holm p >= 0.05)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_xlabel("% 8c/16t vs 6c/12t (ratio of medians, bootstrap 95 % CI); filled = Holm p < 0.05")
    ax.set_title("Phase 2.5 — 8 cores vs 6 cores at stock (grey: same thread count; blue: all cores)", fontsize=10)
    ax.grid(axis="x", color="0.92", lw=0.6)
    fig.tight_layout()
    footer(fig, [p6, p8], f"10 per cell per session ({s6} vs {s8}, across sessions)", me)
    save(fig, "F2k_8cbase_effects.png")


if __name__ == "__main__":
    main()
