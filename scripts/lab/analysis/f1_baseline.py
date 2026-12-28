#!/usr/bin/env python3
"""Phase 1 baselines: table (median, IQR, bootstrap CI) + P1 CPU scaling, P2 memory, GPU comparison.

Usage: f1_baseline.py LABEL=SESSION[+SESSION] ...   e.g. community=S02-F1c+S04-F1c-lat factory=S03-F1f+S05-F1f-lat
Outputs: data/processed/F1_baseline_table.csv, plots/P1_cpu_scaling.png, plots/P2_memory.png,
         plots/F1_gpu_baselines.png, plots/F1_control_drift.png
Between the first two labels: delta of medians with bootstrap CI of the ratio, Hodges-Lehmann, Mann-Whitney U,
Holm over all metrics of the table, BH as secondary.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RNG, bh, caller, compare_two, footer, holm, load_results, multi, save, save_multi, summarize  # noqa: E402

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def main():
    me = caller()
    sets = [a.split("=", 1) for a in sys.argv[1:]]
    frames, paths = [], []
    for label, sessions in sets:
        for sess in sessions.split("+"):  # e.g. community=S02-F1c+S04-F1c-lat
            df, p = load_results(sess)
            df["baseline"] = label
            frames.append(df)
            paths.append(p)
    df = pd.concat(frames)
    v = df[df.valido & ~df.metrica.str.endswith(("_sd", "no_metric", "idle_seconds"))]
    labels = [s[0] for s in sets]

    # ---- table
    rows = []
    for (par, liv, met), g in v.groupby(["parametro", "livello", "metrica"]):
        row = {"parametro": par, "livello": liv, "metrica": met}
        for lab in labels:
            s = summarize(g[g.baseline == lab].valore)
            for k in ("n", "median", "q1", "q3", "ci_lo", "ci_hi", "cv_pct"):
                row[f"{lab}_{k}"] = s.get(k, np.nan)
        if len(labels) >= 2:
            a = g[g.baseline == labels[0]].valore
            b = g[g.baseline == labels[1]].valore
            cmp = compare_two(a, b)
            if cmp:
                row[f"delta_{labels[1]}_vs_{labels[0]}_pct"] = cmp.get("delta_pct", np.nan)
                row.update({k: cmp.get(k, np.nan) for k in ("delta_ci_lo", "delta_ci_hi", "hl_shift", "p_mwu")})
        rows.append(row)
    tab = pd.DataFrame(rows)
    if "p_mwu" in tab:
        # one family = the baseline comparison over every metric (conservative); BH as secondary
        tab["p_holm"] = holm(tab.p_mwu.to_numpy())
        tab["q_bh"] = bh(tab.p_mwu.to_numpy())
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F1_baseline_table.csv"), index=False)
    inval = df[~df.valido].drop_duplicates("run_id")
    print(f"valid runs: {v.run_id.nunique()}  invalid runs: {len(inval)}")
    if len(inval):
        print(inval[["baseline", "run_id", "note"]].to_string(index=False))

    # ---- P1 CPU scaling (stress-ng matrixprod)
    c = v[(v.parametro == "cpu_matrixprod_threads")].copy()
    if len(c):
        c["thr"] = c.livello.astype(int)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ntot = 0
        for i, lab in enumerate(labels):
            g = c[c.baseline == lab].groupby("thr").valore
            med, q1, q3, n = g.median(), g.quantile(.25), g.quantile(.75), g.size()
            ntot += int(n.sum())
            ax.errorbar(med.index + (i - 0.5) * 0.12, med, yerr=[med - q1, q3 - med], fmt="o-", capsize=3,
                        color=COLORS[i], label=f"{lab} (median, IQR)")
            for t, m, k in zip(med.index, med, n):
                ax.annotate(f"n={k}", (t, m), textcoords="offset points", xytext=(4, -10), fontsize=6, color=COLORS[i])
        ax.axvline(6.5, color="0.6", ls=":", lw=1)
        ax.text(6.6, ax.get_ylim()[0], " SMT siblings →", fontsize=7, color="0.4", va="bottom")
        ax.set_xlabel("threads (physical cores first, then SMT siblings)")
        ax.set_ylabel("stress-ng matrixprod bogo ops/s (real time)")
        ax.set_ylim(0, None)
        ax.set_title("P1 — CPU throughput scaling")
        ax.legend(fontsize=7)
        footer(fig, paths, ntot, me)
        save(fig, "P1_cpu_scaling.png")

    # ---- P2 memory: STREAM triad by threads + lat_mem_rd curve
    s = v[(v.parametro == "stream_threads") & (v.metrica == "stream_triad_MBps")].copy()
    lm = v[(v.parametro == "lat_mem_rd") & v.livello.astype(str).str.contains("random")].copy()
    if len(s) or len(lm):
        figs, axs = multi(2, (7.5, 4.8))
        ntot = 0
        for i, lab in enumerate(labels):
            g = s[s.baseline == lab].assign(thr=lambda d: d.livello.astype(int)).groupby("thr").valore
            if len(g.size()):
                med, q1, q3 = g.median() / 1000, g.quantile(.25) / 1000, g.quantile(.75) / 1000
                ntot += int(g.size().sum())
                axs[0].errorbar(med.index + (i - .5) * .25, med, yerr=[med - q1, q3 - med], fmt="o-", capsize=3,
                                color=COLORS[i], label=lab)
            h = lm[lm.baseline == lab].copy()
            if len(h):
                h["mb"] = h.metrica.str.extract(r"latmem_([0-9.e+-]+)MB_ns")[0].astype(float)
                gg = h.groupby("mb").valore
                ntot += len(h)
                axs[1].fill_between(gg.median().index, gg.quantile(.25), gg.quantile(.75), color=COLORS[i], alpha=.25)
                axs[1].plot(gg.median().index, gg.median(), color=COLORS[i], lw=1, label=f"{lab} (median, IQR band)")
        axs[0].set_xlabel("OpenMP threads")
        axs[0].set_ylabel("STREAM Triad (GB/s, 1e9 B/s)")
        axs[0].set_ylim(0, None)
        axs[0].legend(fontsize=7)
        axs[1].set_xscale("log", base=2)
        axs[1].set_xlabel("working set size (MB, log2 scale)")
        axs[1].set_ylabel("load latency (ns)")
        axs[1].set_title("lat_mem_rd random access (-t), stride 128 B, CPU 2")
        axs[1].legend(fontsize=7)
        axs[0].set_title("STREAM Triad bandwidth vs OpenMP threads")
        save_multi(figs, axs, ["P2a_stream_triad.png", "P2b_mem_latency.png"], paths, ntot, me,
                   context="P2 — memory, factory vs community baseline")

    # ---- GPU baselines: relative to first label, per metric
    gm = v[v.bench.isin(["vkpeak", "vkmark", "glmark2", "llama"])]
    if len(gm) and len(labels) >= 1:
        mets = sorted(gm.metrica.unique())
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(mets) + 1.5))
        y = np.arange(len(mets))
        ntot = 0
        for i, lab in enumerate(labels):
            meds, lo, hi = [], [], []
            for m in mets:
                ref = gm[(gm.baseline == labels[0]) & (gm.metrica == m)].valore
                x = gm[(gm.baseline == lab) & (gm.metrica == m)].valore
                ntot += len(x)
                if len(x) and len(ref):
                    r = np.median(ref)
                    meds.append(100 * np.median(x) / r)
                    lo.append(100 * np.quantile(x, .25) / r)
                    hi.append(100 * np.quantile(x, .75) / r)
                else:
                    meds.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            meds, lo, hi = map(np.array, (meds, lo, hi))
            ax.errorbar(meds, y + (i - .5) * .25, xerr=[meds - lo, hi - meds], fmt="o", capsize=3, color=COLORS[i],
                        label=lab)
        ax.axvline(100, color="0.5", lw=.8)
        ax.set_yticks(y, [m.replace("_", " ") for m in mets], fontsize=7)
        ax.set_xlabel(f"result as % of the {labels[0]} baseline median (error bars: IQR)")
        ax.set_ylabel("GPU benchmark metric")
        ax.set_title("GPU benchmarks per baseline")
        ax.legend(fontsize=7)
        footer(fig, paths, ntot, me)
        save(fig, "F1_gpu_baselines.png")

    # ---- control drift
    cc = v[v.parametro == "control"]
    if len(cc):
        fig, ax = plt.subplots(figsize=(8, 3.5))
        for i, lab in enumerate(labels):
            g = cc[cc.baseline == lab].sort_values("ordine")
            if len(g):
                ax.plot(g.ordine, 100 * (g.valore / np.median(g.valore) - 1), "o-", ms=3, color=COLORS[i],
                        label=f"{lab} (median {np.median(g.valore):.0f})")
        ax.axhline(0, color="0.5", lw=.8)
        ax.set_xlabel("run order in session")
        ax.set_ylabel("control vs own median (%)")
        ax.set_title("Interleaved stock control: stress-ng matrixprod 12 threads")
        ax.legend(fontsize=7)
        footer(fig, paths, len(cc), me)
        save(fig, "F1_control_drift.png")


if __name__ == "__main__":
    main()
