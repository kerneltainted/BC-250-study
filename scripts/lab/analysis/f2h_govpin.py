#!/usr/bin/env python3
"""Review S34/S35 experiment 3 — does the GPU governor cause the slow cyclictest samples by timer coalescing?

Usage: f2h_govpin.py [S43=S43-F2h-govpin] [S43b=S43b-F2h-govslack1]
S43: base (governor unpinned, slack 50 us) vs gov_cpu15 (all governor threads pinned to CPU 15).
S43b: base vs slack1 (timerslack 1 ns on every governor thread; the S43 'slack0' arm was invalid: writing 0
resets the slack to the 50 us default, readback mismatch 10/10).
Per run and per CPU (cyclictest --smp: thread i on CPU i, histogram 1 us bins): slow_pct = % samples > SLOW_US
(9 us, as cyclic_modes.py). Predictions: gov_cpu15 -> the excess moves to CPU 15 (other CPUs drop);
slack1 -> less coalescing, fewer slow samples. Per-CPU MWU vs the base of the same session, Holm over 16 CPUs;
all-CPU pooled slow_pct per run as the primary metric (MWU, Holm over the 2 comparisons).
Outputs: data/processed/F2h_govpin_percpu.csv, F2h_govpin_runs.csv, plots/F2h_govpin_percpu.png
"""
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import multi, save_multi, PROC, RAW, caller, compare_two, footer, holm, load_results, save  # noqa: E402

SLOW_US = 9


def per_cpu(path):
    d = json.load(open(path))
    out = {}
    for t in d["thread"].values():
        h = t["histogram"]
        tot = slow = 0
        for k, v in h.items():
            k, v = int(k), int(v)
            tot += v
            if k > SLOW_US:
                slow += v
        over = int(t["cycles"]) - tot        # samples beyond the histogram range (overflow) count as slow
        out[int(t["cpu"])] = (100 * (slow + max(over, 0)) / max(int(t["cycles"]), 1), int(t["cycles"]))
    return out


def main():
    me = caller()
    s43 = sys.argv[1] if len(sys.argv) > 1 else "S43-F2h-govpin"
    s43b = sys.argv[2] if len(sys.argv) > 2 else "S43b-F2h-govslack1"
    rows, raws = [], []
    for s in (s43, s43b):
        df, p = load_results(s)
        raws.append(p)
        ok = df[df.valido & (df.bench == "cyclic")].drop_duplicates("run_id")
        for _, r in ok.iterrows():
            art = os.path.join(RAW, s, "runs", f"{r.run_id}.art")
            if not os.path.exists(art):
                continue
            for cpu, (pct, cyc) in per_cpu(art).items():
                rows.append({"session": s, "cond": r.livello, "run_id": r.run_id, "cpu": cpu, "slow_pct": pct,
                             "cycles": cyc})
    pc = pd.DataFrame(rows)
    os.makedirs(PROC, exist_ok=True)
    runs = pc.groupby(["session", "cond", "run_id"]).apply(
        lambda g: pd.Series({"slow_pct_all": np.average(g.slow_pct, weights=g.cycles),
                             "slow_pct_cpu15": g[g.cpu == 15].slow_pct.mean(),
                             "slow_pct_others": np.average(g[g.cpu != 15].slow_pct, weights=g[g.cpu != 15].cycles)}),
        include_groups=False).reset_index()
    runs.to_csv(os.path.join(PROC, "F2h_govpin_runs.csv"), index=False)

    comp = []
    for s, arm in ((s43, "gov_cpu15"), (s43b, "slack1")):
        b, x = runs[(runs.session == s) & (runs.cond == "base")], runs[(runs.session == s) & (runs.cond == arm)]
        for m in ("slow_pct_all", "slow_pct_cpu15", "slow_pct_others"):
            r = compare_two(b[m], x[m])
            comp.append({"session": s, "arm": arm, "metric": m, "n_base": len(b), "n_arm": len(x),
                         "base_med": b[m].median(), "arm_med": x[m].median(), **r})
        for cpu in range(16):
            bb = pc[(pc.session == s) & (pc.cond == "base") & (pc.cpu == cpu)].slow_pct
            xx = pc[(pc.session == s) & (pc.cond == arm) & (pc.cpu == cpu)].slow_pct
            r = compare_two(bb, xx)
            comp.append({"session": s, "arm": arm, "metric": f"cpu{cpu:02d}", "n_base": len(bb), "n_arm": len(xx),
                         "base_med": bb.median(), "arm_med": xx.median(), **r})
    ct = pd.DataFrame(comp)
    ct["p_holm"] = np.nan
    prim = ct.metric == "slow_pct_all"
    ct.loc[prim, "p_holm"] = holm(ct.loc[prim, "p_mwu"].to_numpy())
    for (s, arm), idx in ct[ct.metric.str.startswith("cpu")].groupby(["session", "arm"]).groups.items():
        ct.loc[idx, "p_holm"] = holm(ct.loc[idx, "p_mwu"].to_numpy())
    ct.to_csv(os.path.join(PROC, "F2h_govpin_percpu.csv"), index=False)
    pd.set_option("display.width", 200)
    print(ct[["session", "arm", "metric", "n_base", "n_arm", "base_med", "arm_med", "hl_shift", "p_mwu",
              "p_holm"]].to_string(index=False, float_format=lambda f: f"{f:.3g}"))

    figs, axs = multi(2, (7.5, 4.8))
    for ax, (s, arm, lab) in zip(axs, ((s43, "gov_cpu15", "governor pinned to CPU 15"),
                                       (s43b, "slack1", "governor timerslack 1 ns"))):
        for k, (cond, colr, name) in enumerate((("base", "0.45", "base (unpinned, slack 50 us)"), (arm, "#d0542a", lab))):
            g = pc[(pc.session == s) & (pc.cond == cond)]
            med = g.groupby("cpu").slow_pct.median()
            q1 = g.groupby("cpu").slow_pct.quantile(0.25)
            q3 = g.groupby("cpu").slow_pct.quantile(0.75)
            n = g.run_id.nunique()
            x = med.index + (k - 0.5) * 0.36
            ax.bar(x, med, width=0.34, color=colr, label=f"{name} (n={n} runs)")
            ax.errorbar(x, med, yerr=[med - q1, q3 - med], fmt="none", ecolor="k", lw=0.7, capsize=1.5)
        ax.set_xticks(range(16))
        ax.set_xlabel("CPU (cyclictest thread pinned per CPU)")
        ax.set_title(f"{s}: {lab}", fontsize=9)
        ax.legend(fontsize=7)
    for ax in axs:
        ax.set_ylabel(f"% of samples >= {SLOW_US + 1} µs per CPU (median, IQR bars)")
    save_multi(figs, axs, ['F2h_govpin_pinned_cpu15.png', 'F2h_govpin_slack1.png'], raws, int(pc.run_id.nunique()), me, context="cyclictest slow samples per CPU under full load, community GPU governor active (8c/16t)")


if __name__ == "__main__":
    main()
