#!/usr/bin/env python3
"""Phase 2.1d — cause of the sched_ext throughput loss (S07): scx with cpufreq performance.

Usage: f2i_scx.py SESSION   (S24-F2i-scxperf)
Outputs: data/processed/F2i_scx_table.csv, plots/F2i_scx_effects.png, plots/F2i_scx_cpufreq.png
Question: S07 found scx_lavd -34 % 7z, -39 % matrixprod all with schedutil. If the loss is a frequency
(cpufreq) effect, scx_lavd_perf should recover towards gov_perf; if it is placement/occupancy, not.
Comparisons: every condition vs base, plus scx_lavd_perf vs scx_lavd and scx_*_perf vs gov_perf.
CPU clock: collector cpu_mhz_mean / cpu_mhz_max = /proc/cpuinfo "cpu MHz" (APERF/MPERF-based on busy CPUs, TSC-scaled:
3500 MHz reads 3493.3; the value of idle CPUs is not a measure of occupancy) over CPUs, 1 Hz, within each run window,
trimmed 2 s at start / 1 s at end (review 2026-11-08 C2: earlier labelled 'scaling_cur_freq, requested' by mistake).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (multi, save_multi, PROC, adjust, caller, compare_two, effects_figure, footer, load_results,  # noqa: E402
                    load_timeseries, save, summarize)

ORDER = ["base", "gov_perf", "scx_lavd", "scx_lavd_perf", "scx_bpfland_perf"]
COL = dict(zip(ORDER, ["0.3", "#DD8452", "#C44E52", "#4C72B0", "#55A868"]))
PAIRS = [("scx_lavd", "scx_lavd_perf"), ("gov_perf", "scx_lavd_perf"), ("gov_perf", "scx_bpfland_perf")]
THROUGHPUT = ["cpu_bogo_ops_s", "sysbench_cpu_events_s", "7z_total_mips", "stream_triad_MBps"]
SECONDARY = ["7z_compress_rating_mips", "7z_decompress_rating_mips", "stream_copy_MBps"]
BENCH_ORDER = ["cpu_mp_1t", "cpu_mp_all", "sysbench_6t", "7z_all", "stream_6t"]


def run_clock(v, sess):
    ts, _ = load_timeseries(sess)
    for c in ("t_unix", "cpu_mhz_mean", "cpu_mhz_max"):
        ts[c] = pd.to_numeric(ts[c], errors="coerce")
    out = []
    for rid, g in v.groupby("run_id"):
        t0, t1 = g.t_start.iloc[0], g.t_end.iloc[0]
        w = ts[(ts.t_unix >= t0 + 2) & (ts.t_unix <= t1 - 1)]
        if len(w):
            out.append({"run_id": rid, "parametro": g.parametro.iloc[0], "cond": g.cond.iloc[0],
                        "cpu_mhz_mean": w.cpu_mhz_mean.median(), "cpu_mhz_max": w.cpu_mhz_max.median(),
                        "samples": len(w)})
    return pd.DataFrame(out)


def main():
    me = caller()
    sess = sys.argv[1]
    df, path = load_results(sess)
    inval = df[~df.valido].drop_duplicates("run_id")
    print(f"valid runs: {df[df.valido].run_id.nunique()}  invalid: {len(inval)}")
    if len(inval):
        print(inval[["run_id", "note"]].to_string(index=False))
    v = df[df.valido & (df.parametro != "control") & ~df.metrica.str.endswith("_sd")].copy()
    v["cond"] = v.livello.astype(str)

    rows = []
    for (par, met), g in v.groupby(["parametro", "metrica"]):
        if met not in THROUGHPUT + SECONDARY:
            continue
        x = {c: g[g.cond == c].valore for c in ORDER}
        for c in ORDER:
            if len(x[c]):
                r = {"parametro": par, "metrica": met, "cond": c, "ref": "", **summarize(x[c])}
                if c != "base":
                    r.update({"ref": "base", **compare_two(x["base"], x[c])})
                rows.append(r)
        for a, b in PAIRS:
            if len(x[a]) and len(x[b]):
                rows.append({"parametro": par, "metrica": met, "cond": f"{b} vs {a}", "ref": a,
                             **compare_two(x[a], x[b])})
    tab = pd.DataFrame(rows)
    for c in ("delta_pct", "delta_ci_lo", "delta_ci_hi", "hl_shift", "p_mwu"):
        if c not in tab:
            tab[c] = np.nan
    tab = adjust(tab)

    clk = run_clock(v, sess)
    for (par, c), g in clk.groupby(["parametro", "cond"]):
        rows_c = {"parametro": par, "metrica": "cpu_mhz_mean (collector)", "cond": c, "ref": "",
                  **summarize(g.cpu_mhz_mean)}
        tab = pd.concat([tab, pd.DataFrame([rows_c])], ignore_index=True)
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F2i_scx_table.csv"), index=False)

    cols = ["parametro", "metrica", "cond", "n", "median", "delta_pct", "delta_ci_lo", "delta_ci_hi", "p_mwu",
            "p_holm", "relevant"]
    with pd.option_context("display.width", 220, "display.max_rows", 300):
        prim = tab[tab.metrica.isin(THROUGHPUT) & tab.delta_pct.notna()]
        print(prim.reindex(columns=cols).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        pv = clk.pivot_table(index="parametro", columns="cond", values="cpu_mhz_mean", aggfunc="median")
        print("median CPU MHz (collector, mean over CPUs) per run:\n", pv.reindex(columns=ORDER).round(0))

    # ---- effects vs base
    keys = [(p, m) for p in BENCH_ORDER for m in THROUGHPUT + ["7z_compress_rating_mips"]
            if len(tab[(tab.parametro == p) & (tab.metrica == m)])]
    series = [(c, c, COL[c]) for c in ORDER[1:]]
    fig, ntot = effects_figure(tab, keys, series,
                               "Phase 2.1d — sched_ext with cpufreq performance vs base (schedutil, EEVDF)",
                               "% vs base condition (median)")
    footer(fig, [path], ntot, me)
    save(fig, "F2i_scx_effects.png")

    # ---- CPU clock per run (/proc/cpuinfo cpu MHz, effective on busy CPUs); review 2026-11-08 M5: the mean over CPUs includes idle CPUs
    # (1-thread runs!), so the busiest CPU (max over CPUs) is shown too
    figs, axs = multi(2, (7.5, 4.8))
    w = 0.8 / len(ORDER)
    for ax, col_y, ttl in [(axs[0], "cpu_mhz_mean", "mean over all CPUs (includes idle CPUs)"),
                           (axs[1], "cpu_mhz_max", "max over CPUs (busiest CPU)")]:
        for k, c in enumerate(ORDER):
            for j, par in enumerate(BENCH_ORDER):
                y = clk[(clk.cond == c) & (clk.parametro == par)][col_y].to_numpy()
                if not len(y):
                    continue
                xpos = j + (k - (len(ORDER) - 1) / 2) * w
                ax.scatter(np.full(len(y), xpos) + (np.random.default_rng(j * 10 + k).random(len(y)) - .5) * w * .5,
                           y, s=9, color=COL[c], alpha=.6, lw=0,
                           label=f"{c} (n/cell={len(y)})" if (j == 0 and ax is axs[0]) else None)
                ax.hlines(np.median(y), xpos - w * .4, xpos + w * .4, color="k", lw=1.2)
        ax.set_xticks(range(len(BENCH_ORDER)), BENCH_ORDER, fontsize=8)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("benchmark (dots = runs, black bar = median; one colour per scheduler condition)")
        ax.set_ylabel("CPU clock, MHz (/proc/cpuinfo; per-run median of 1 Hz samples)")
        ax.grid(axis="y", color="0.92", lw=0.6)
    axs[0].set_ylabel("CPU MHz (/proc/cpuinfo, APERF/MPERF on busy CPUs;\nper-run median of 1 Hz samples)", fontsize=8)
    fig.legend(fontsize=7, ncol=len(ORDER), loc="upper center", bbox_to_anchor=(0.5, 0.95), frameon=False)
    save_multi(figs, axs, ['F2i_scx_cpufreq_mean.png', 'F2i_scx_cpufreq_max.png'], [path, os.path.join(os.path.dirname(path), "timeseries.csv")], len(clk), me, shared_legend=True, context="CPU clock during each run (/proc/cpuinfo; effective on busy CPUs only)")


if __name__ == "__main__":
    main()
