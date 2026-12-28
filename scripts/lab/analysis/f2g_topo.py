#!/usr/bin/env python3
"""Phase 2.1c — topology, pinning and scheduler knobs (S21-F2g-topo).

Usage: f2g_topo.py SESSION
Outputs: data/processed/F2g_topo_table.csv
         plots/F2g_placement.png   (thread placement per benchmark, absolute values, all runs shown)
         plots/F2g_sched_knobs.png (EEVDF slice / migration cost / THP defrag, % vs base)
         plots/F2g_cyclictest.png, plots/F2g_control_drift.png
Placement reference per parametro: spread (6t), split (3t STREAM), same_ccx (IPC pipe).
Knob cells reuse the base cell with the same benchmark/placement as reference.
Statistics: median, IQR, bootstrap 95 % CI; permutation test on medians (20k resamples).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (multi, save_multi, PROC, RNG, adjust, caller, compare_two, effects_figure, footer, load_results,  # noqa: E402
                    save, summarize)

KNOBS = ["slice_10ms", "migcost_5ms", "thp_defrag_always"]
MAIN = {"7z_6t": "7z_total_mips", "sysbench_6t": "sysbench_cpu_events_s", "stream_6t": "stream_triad_MBps",
        "stream_3t": "stream_triad_MBps", "ipc_pipe": "pipe_bogo_ops_s", "cpu_mp_all": "cpu_bogo_ops_s"}
PLACE_REF = {"7z_6t": "spread", "sysbench_6t": "spread", "stream_6t": "spread", "stream_3t": "split",
             "ipc_pipe": "same_ccx"}
PLACE_ORDER = {"7z_6t": ["spread", "unpinned", "ccx0_smt"], "sysbench_6t": ["spread", "unpinned", "ccx0_smt"],
               "stream_6t": ["spread", "unpinned", "ccx0_smt"], "stream_3t": ["split", "ccx0"],
               "ipc_pipe": ["smt", "same_ccx", "cross_ccx"]}
# base cell used as reference for each knob cell (knob cells run with these placements)
KNOB_REF = {"7z_6t": "spread", "sysbench_6t": "unpinned", "stream_6t": "spread", "cpu_mp_all": "base",
            "cyclictest_load": "base"}
TITLE = {"7z_6t": "7-Zip benchmark, 6 threads", "sysbench_6t": "sysbench cpu, 6 threads",
         "stream_6t": "STREAM triad, 6 threads", "stream_3t": "STREAM triad, 3 threads",
         "ipc_pipe": "stress-ng pipe, 2 threads (CPU mask)"}
YL = {"7z_6t": "7-Zip total rating", "sysbench_6t": "sysbench events/s", "stream_6t": "STREAM triad bandwidth",
      "stream_3t": "STREAM triad bandwidth", "ipc_pipe": "pipe throughput"}
TICK = {"ccx0_smt": "ccx0_smt\n(3 cores+SMT)", ("stream_6t", "unpinned"): "unpinned*\n(OMP spread)"}
COL = {"spread": "0.3", "split": "0.3", "same_ccx": "0.3", "unpinned": "#4C72B0", "ccx0_smt": "#C44E52",
       "ccx0": "#C44E52", "smt": "#55A868", "cross_ccx": "#C44E52", "slice_10ms": "#4C72B0",
       "migcost_5ms": "#DD8452", "thp_defrag_always": "#8172B2"}


def row(par, met, ref_lab, lab, ref, x):
    r = {"parametro": par, "metrica": met, "ref": ref_lab, "livello": lab, **summarize(x)}
    if lab != ref_lab:
        r.update(compare_two(ref, x))
    return r


def main():
    me = caller()
    sess = sys.argv[1]
    df, path = load_results(sess)
    inval = df[~df.valido].drop_duplicates("run_id")
    print(f"valid runs: {df[df.valido].run_id.nunique()}  invalid: {len(inval)}")
    if len(inval):
        print(inval[["run_id", "note"]].to_string(index=False))
    v = df[df.valido & (df.parametro != "control") & ~df.metrica.str.endswith("_sd")].copy()
    v["livello"] = v.livello.astype(str)
    rows = []
    for (par, met), g in v.groupby(["parametro", "metrica"]):
        if par in PLACE_REF:
            ref = g[g.livello == PLACE_REF[par]].valore
            for lab in PLACE_ORDER[par]:
                x = g[g.livello == lab].valore
                if len(x):
                    rows.append(row(par, met, PLACE_REF[par], lab, ref, x))
        if par in KNOB_REF:
            ref = g[g.livello == KNOB_REF[par]].valore
            if par not in PLACE_REF:
                rows.append(row(par, met, KNOB_REF[par], KNOB_REF[par], ref, ref))
            for lab in KNOBS:
                x = g[g.livello == lab].valore
                if len(x):
                    rows.append(row(par, met, KNOB_REF[par], lab, ref, x))
    tab = pd.DataFrame(rows)
    tab["cond"] = tab.livello
    tab = adjust(tab, family_col="cond")
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F2g_topo_table.csv"), index=False)
    show = tab[(tab.livello != tab.ref) & (tab.metrica.isin(list(MAIN.values()) +
                                                            ["cyclic_p99_us", "cyclic_p999_us", "cyclic_max_us"]))]
    print(show.reindex(columns=["parametro", "metrica", "ref", "livello", "n", "median", "delta_pct",
                                "delta_ci_lo", "delta_ci_hi", "p_mwu", "p_holm", "relevant"])
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    # ---- placement: absolute values, one panel per benchmark
    pars = list(PLACE_ORDER)
    figs, axs = multi(len(pars), (6.5, 4.6))
    ntot = 0
    for ax, par in zip(axs, pars):
        met = MAIN[par]
        labs = PLACE_ORDER[par]
        data = [v[(v.parametro == par) & (v.metrica == met) & (v.livello == lab)].valore.values for lab in labs]
        scale = 1e3 if "MBps" in met else (1e6 if "pipe" in met else 1)
        unit = "GB/s" if scale == 1e3 else ("M bogo-ops/s" if scale == 1e6 else met.split("_")[-2])
        for k, d in enumerate(data):
            ntot += len(d)
            if not len(d):
                continue
            d = d / scale
            q1, med, q3 = np.quantile(d, [.25, .5, .75])
            ax.bar(k, med, color=COL.get(labs[k], "0.5"), alpha=.75)
            ax.errorbar(k, med, yerr=[[med - q1], [q3 - med]], color="k", capsize=3, lw=1)
            ax.scatter(np.full(len(d), k) + RNG.uniform(-.15, .15, len(d)), d, s=6, color="k", zorder=3)
            ax.text(k, 0, f"n={len(d)}", ha="center", va="bottom", fontsize=6, color="w")
        ax.set_xticks(range(len(labs)), [TICK.get((par, lab), TICK.get(lab, lab)) for lab in labs],
                      rotation=0, fontsize=8)
        ax.set_title(TITLE[par], fontsize=9)
        ax.set_ylabel(f"{YL[par]} ({unit})", fontsize=9)
        ax.set_xlabel("thread placement (bar = median, whiskers = IQR, dots = runs)")
    save_multi(figs, axs, [f"F2g_placement_{par}.png" for par in pars], [path], ntot, me,
               context="Thread placement on 2 CCX x 3 cores (CPU 0-5 | 6-11), 6c/12t")

    # ---- scheduler / THP knobs, % vs base cell (only one-thread-per-CPU, non-oversubscribed cells: see review T5)
    keys = [(p, MAIN[p]) for p in KNOB_REF if p in MAIN]
    series = [(k, k, COL[k]) for k in KNOBS]
    fig, ntot = effects_figure(tab[tab.ref.isin(list(KNOB_REF.values()))], keys, series,
                               "Phase 2.1c — EEVDF base_slice 2.8→10 ms, migration_cost 0.5→5 ms, "
                               "THP defrag madvise→always", "% vs base cell with the same placement (median)")
    footer(fig, [path], ntot, me)
    save(fig, "F2g_sched_knobs.png")
    # cyclictest: see cyclic_modes.py (bimodal; p99 is not a tail) -> plots/P11_cyclictest_modes.png

    c = df[df.valido & (df.parametro == "control")].sort_values("ordine")
    if len(c):
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.plot(c.ordine, 100 * (c.valore / np.median(c.valore) - 1), "o-", ms=3, color="#55A868")
        ax.axhline(0, color="0.5", lw=.8)
        ax.set_xlabel("run order")
        ax.set_ylabel("control vs median (%)")
        ax.set_title(f"F2g interleaved control, median {np.median(c.valore):.0f} (n={len(c)})")
        footer(fig, [path], len(c), me)
        save(fig, "F2g_control_drift.png")


if __name__ == "__main__":
    main()
