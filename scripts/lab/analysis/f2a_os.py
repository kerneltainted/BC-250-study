#!/usr/bin/env python3
"""Phase 2.1a — OS runtime knobs vs base condition.

Usage: f2a_os.py SESSION
Outputs: data/processed/F2a_os_table.csv, plots/F2a_os_effects.png (throughput, % vs base),
         plots/F2a_control_drift.png  (cyclictest -> cyclic_modes.py, plots/P11_cyclictest_modes.png)
Statistics: median, IQR, bootstrap 95 % CI; vs base: delta of medians with bootstrap CI of the ratio,
Hodges-Lehmann shift, Mann-Whitney U; Holm within each knob (primary metrics), BH over the table.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PROC, RNG, adjust, caller, compare_two, effects_figure, footer, load_results,  # noqa: E402
                    save, summarize)

ORDER = ["base", "smt_off", "thp_never", "thp_madvise", "gov_perf", "scx_lavd", "scx_bpfland"]
COL = dict(zip(ORDER, ["0.3", "#4C72B0", "#55A868", "#8172B2", "#DD8452", "#C44E52", "#937860"]))
THROUGHPUT = ["cpu_bogo_ops_s", "sysbench_cpu_events_s", "7z_total_mips", "stream_triad_MBps",
              "llama_pp512_tok_s", "llama_tg128_tok_s"]


def main():
    me = caller()
    sess = sys.argv[1]
    df, path = load_results(sess)
    v = df[df.valido & (df.parametro != "control") & ~df.metrica.str.endswith("_sd")].copy()
    v["cond"] = v.livello.astype(str)
    rows = []
    for (par, met), g in v.groupby(["parametro", "metrica"]):
        base = g[g.cond == "base"].valore
        for c in ORDER:
            x = g[g.cond == c].valore
            if not len(x):
                continue
            r = {"parametro": par, "metrica": met, "cond": c, **summarize(x)}
            if c != "base":
                r.update(compare_two(base, x))
            rows.append(r)
    tab = adjust(pd.DataFrame(rows))
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F2a_os_table.csv"), index=False)
    inval = df[~df.valido].drop_duplicates("run_id")
    print(f"valid runs: {df[df.valido].run_id.nunique()}  invalid: {len(inval)}")
    if len(inval):
        print(inval[["run_id", "note"]].to_string(index=False))
    show = tab[(tab.cond != "base") & tab.primary][["parametro", "metrica", "cond", "n", "median", "delta_pct",
                                                     "delta_ci_lo", "delta_ci_hi", "p_mwu", "p_holm", "q_bh",
                                                     "relevant"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    # ---- throughput effects: % vs base with CI of the effect; 7z compress shown as secondary
    keys = (tab[tab.metrica.isin(THROUGHPUT + ["7z_compress_rating_mips"])][["parametro", "metrica"]]
            .drop_duplicates().values.tolist())
    series = [(c, c + (" (6 CPUs: 'all' loads halve)" if c == "smt_off" else ""), COL[c]) for c in ORDER[1:]]
    fig, ntot = effects_figure(tab, keys, series, "Phase 2.1a — OS runtime knobs vs base, throughput",
                               "% vs base condition (median)")
    footer(fig, [path], ntot, me)
    save(fig, "F2a_os_effects.png")
    # cyclictest: see cyclic_modes.py (bimodal; p99 is not a tail) -> plots/P11_cyclictest_modes.png

    # ---- control drift
    c = df[df.valido & (df.parametro == "control")].sort_values("ordine")
    if len(c):
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.plot(c.ordine, 100 * (c.valore / np.median(c.valore) - 1), "o-", ms=3, color="#55A868")
        ax.axhline(0, color="0.5", lw=.8)
        ax.set_xlabel("run order")
        ax.set_ylabel("control vs median (%)")
        ax.set_title(f"F2a interleaved control (base condition), median {np.median(c.valore):.0f}")
        footer(fig, [path], len(c), me)
        save(fig, "F2a_control_drift.png")


if __name__ == "__main__":
    main()
