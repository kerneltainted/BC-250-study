#!/usr/bin/env python3
"""Review C1 — is the S39 STREAM 6t -21 % (8c vs 6c) a CCX placement artifact? (S49)

Usage: f2k_streamccx.py [SESSION=S49-F2k-streamccx]
8c L3 map (env.json cpu_topology): CPUs 0-7 = CCX0, 8-15 = CCX1; SMT siblings (2k, 2k+1). Arms interleaved, n=10:
6t 4+2 cores per CCX (taskset 0,2,4,6,8,10 = the S39 list), 6t 3+3 (0,2,4,8,10,12), 8t 4+4 (0,2,...,14).
CPU stock, GPU governor stopped (= S39 state). Effects vs 6t 4+2: ratio of medians, bootstrap 95 % CI, MWU, Holm.
Cross-session reference (descriptive): S39 stream_6t / stream_8t (8c) and S33 stream_6t (6c, 3+3 by construction).
Outputs: data/processed/F2k_streamccx_table.csv, plots/F2k_streamccx.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, adjust, caller, compare_two, footer, load_results, save, summarize  # noqa: E402

MET = "stream_triad_MBps"
ARMS = [("stream_6t_ccx42", "6t, 4+2 per CCX\n(S39 list)"), ("stream_6t_ccx33", "6t, 3+3 per CCX"),
        ("stream_8t_ccx44", "8t, 4+4 per CCX")]
REF = [("S39-F2k-8cbase", "stream_6t", "S39 8c 6t (4+2)"), ("S39-F2k-8cbase", "stream_8t", "S39 8c 8t (4+4)"),
       ("S33-F2j-cpumeas", "stream_6t", "S33 6c 6t (3+3)")]


def main():
    me = caller()
    s = sys.argv[1] if len(sys.argv) > 1 else "S49-F2k-streamccx"
    df, path = load_results(s)
    v = df[df.valido & (df.metrica == MET)]
    print(f"valid runs: {df[df.valido].run_id.nunique()}  invalid: {df[~df.valido].run_id.nunique()}")
    ref = v[v.parametro == ARMS[0][0]].valore.to_numpy(float)
    rows = []
    for par, lab in ARMS:
        x = v[v.parametro == par].valore.to_numpy(float)
        r = {"session": s, "parametro": par, "metrica": MET, "cond": par, **summarize(x)}
        if par != ARMS[0][0]:
            r.update(compare_two(ref, x))
        rows.append(r)
    tab = adjust(pd.DataFrame(rows), family_col=None)   # one family over both arms (review 10/11 I3)
    raws = [path]
    for rs, par, lab in REF:
        d, p = load_results(rs)
        d = d[d.valido & (d.metrica == MET) & (d.parametro == par)]
        if rs.startswith("S33"):
            d = d[d.livello.astype(str) == "base"]
        x = d.valore.to_numpy(float)
        if len(x):
            raws.append(p)
            tab = pd.concat([tab, pd.DataFrame([{"session": rs, "parametro": par, "metrica": MET, "cond": lab,
                                                 **summarize(x)}])], ignore_index=True)
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F2k_streamccx_table.csv"), index=False)
    pd.set_option("display.width", 200)
    print(tab.reindex(columns=["session", "cond", "n", "median", "ci_lo", "ci_hi", "delta_pct", "delta_ci_lo",
                               "delta_ci_hi", "p_holm"]).to_string(index=False, float_format=lambda f: f"{f:.4g}"))

    fig, ax = plt.subplots(figsize=(8.5, 4))
    labs = [lab for _, lab in ARMS] + [lab for _, _, lab in REF]
    groups = [v[v.parametro == par].valore.to_numpy(float) / 1000 for par, _ in ARMS]
    for rs, par, lab in REF:
        d, _ = load_results(rs)
        d = d[d.valido & (d.metrica == MET) & (d.parametro == par)]
        if rs.startswith("S33"):
            d = d[d.livello.astype(str) == "base"]
        groups.append(d.valore.to_numpy(float) / 1000)
    for k, y in enumerate(groups):
        col = "#4C72B0" if k < len(ARMS) else "0.6"
        jit = (np.random.default_rng(k).random(len(y)) - .5) * .3
        ax.scatter(k + jit, y, s=14, color=col, alpha=.8, lw=0)
        if len(y):
            q1, q2, q3 = np.percentile(y, [25, 50, 75])
            ax.errorbar(k + .3, q2, yerr=[[q2 - q1], [q3 - q2]], fmt="_", color="k", ms=10, capsize=2, lw=1)
            ax.text(k, q3 + 0.6, f"n={len(y)}", ha="center", fontsize=7)
    ax.axvline(len(ARMS) - .5, color="0.8", lw=0.8)
    ax.set_ylim(top=ax.get_ylim()[1] + 1.2)
    ax.set_xticks(range(len(labs)), labs, fontsize=7.5)
    ax.set_ylabel("STREAM triad bandwidth (GB/s)")
    ax.set_xlabel("thread placement (blue: this session, per-CCX placements; grey: references from earlier sessions)")
    ax.set_title(f"{s}: STREAM triad vs thread placement per CCX (8c/16t, CPU stock); grey = earlier sessions",
                 fontsize=9)
    ax.grid(axis="y", color="0.92", lw=0.6)
    fig.tight_layout()
    footer(fig, list(dict.fromkeys(raws)), int(sum(len(g) for g in groups)), me)
    print(save(fig, "F2k_streamccx.png"))


if __name__ == "__main__":
    main()
