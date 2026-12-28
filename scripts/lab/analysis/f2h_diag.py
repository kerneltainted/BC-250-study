#!/usr/bin/env python3
"""Phase 2.1d (measurement part, S22-F2h-diag): STREAM per-CCX ceiling and latency under load.

Usage: f2h_diag.py SESSION
Outputs: data/processed/F2h_diag_table.csv, plots/F2h_stream_curve.png, plots/F2h_latmem_load.png
(cyclictest interval 1000 vs 1013 us -> cyclic_modes.py, family "F2h interval").

STREAM traffic model (binary inspected 2026-11-07): copy = glibc memcpy (non-temporal stores, no RFO,
real traffic = reported); scale/add/triad = normal stores with RFO (real = reported x 3/2 for scale,
x 4/3 for add/triad). Reads include the RFO share. The model is declared, not measured.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import multi, save_multi, PROC, adjust, bh, caller, compare_two, footer, holm, load_results, save, summarize  # noqa: E402

CURVE = ["1t_c0", "1t_c6", "2t_ccx0", "2t_split", "3t_ccx0", "6t_spread"]
CPUS = {"1t_c0": "0", "1t_c6": "6", "2t_ccx0": "0,2", "2t_split": "0,6", "3t_ccx0": "0,2,4",
        "6t_spread": "0,2,4,6,8,10"}
KERNELS = ["copy", "scale", "add", "triad"]
# (real traffic / reported, read share of real traffic)
MODEL = {"copy": (1.0, 0.5), "scale": (1.5, 2 / 3), "add": (4 / 3, 3 / 4), "triad": (4 / 3, 3 / 4)}
COL = {"copy": "#4C72B0", "scale": "#DD8452", "add": "#55A868", "triad": "#C44E52"}
# pairs that answer a question: symmetry, 2t same vs split CCX, 2t vs 3t on one CCX
PAIRS = [("1t_c0", "1t_c6"), ("2t_ccx0", "2t_split"), ("2t_ccx0", "3t_ccx0")]


def main():
    me = caller()
    sess = sys.argv[1]
    df, path = load_results(sess)
    inval = df[~df.valido].drop_duplicates("run_id")
    print(f"valid runs: {df[df.valido].run_id.nunique()}  invalid: {len(inval)}")
    if len(inval):
        print(inval[["run_id", "note"]].to_string(index=False))
    v = df[df.valido & (df.parametro != "control")].copy()

    rows = []
    st = v[v.parametro == "stream_curve"]
    for k in KERNELS:
        met = f"stream_{k}_MBps"
        for lv in CURVE:
            x = st[(st.livello == lv) & (st.metrica == met)].valore / 1e3
            if len(x):
                s = summarize(x)
                f, rd = MODEL[k]
                rows.append({"parametro": "stream_curve", "metrica": met, "cond": lv, "ref": "", **s,
                             "real_GBps": s["median"] * f, "read_GBps": s["median"] * f * rd})
        for a, b in PAIRS:
            xa = st[(st.livello == a) & (st.metrica == met)].valore
            xb = st[(st.livello == b) & (st.metrica == met)].valore
            if len(xa) and len(xb):
                rows.append({"parametro": "stream_curve", "metrica": met, "cond": f"{b} vs {a}", "ref": a,
                             **compare_two(xa, xb)})
    lm = v[v.parametro == "latmem_load"]
    for met in sorted(lm.metrica.unique()):
        for lv in ["c6_idle", "c6_bgccx0"]:
            x = lm[(lm.livello == lv) & (lm.metrica == met)].valore
            if len(x):
                rows.append({"parametro": "latmem_load", "metrica": met, "cond": lv, "ref": "", **summarize(x)})
        xa = lm[(lm.livello == "c6_idle") & (lm.metrica == met)].valore
        xb = lm[(lm.livello == "c6_bgccx0") & (lm.metrica == met)].valore
        if len(xa) >= 3 and len(xb) >= 3:
            rows.append({"parametro": "latmem_load", "metrica": met, "cond": "c6_bgccx0 vs c6_idle",
                         "ref": "c6_idle", **compare_two(xa, xb)})
    tab = adjust(pd.DataFrame(rows))
    # review 2026-11-08 I6: ~120 lat_mem_rd sizes -> Holm and BH over ALL sizes of the CCX0-load comparison
    # (no post-hoc choice of primary sizes); per-size p values without correction are descriptive only.
    lmt = (tab.parametro == "latmem_load") & (tab.cond == "c6_bgccx0 vs c6_idle") & tab.p_mwu.notna()
    tab.loc[lmt, "p_holm_allsizes"] = holm(tab.loc[lmt, "p_mwu"].to_numpy())
    tab.loc[lmt, "q_bh_allsizes"] = bh(tab.loc[lmt, "p_mwu"].to_numpy())
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F2h_diag_table.csv"), index=False)
    cols = ["metrica", "cond", "n", "median", "real_GBps", "read_GBps", "delta_pct", "delta_ci_lo", "delta_ci_hi",
            "p_mwu"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(tab[tab.parametro == "stream_curve"].reindex(columns=cols).round(3).to_string(index=False))
        big = [m for m in lm.metrica.unique() if m.startswith("latmem_")]
        big = sorted(big, key=lambda m: float(m.split("_")[1].rstrip("MB")))[-3:]
        print(tab[(tab.parametro == "latmem_load") & tab.metrica.isin(big)].reindex(columns=cols)
              .round(3).to_string(index=False))
        lm_c = tab[lmt].copy()
        lm_c["mb"] = lm_c.metrica.str.extract(r"latmem_([\d.]+)MB")[0].astype(float)
        print(f"lat_mem sizes tested: {len(lm_c)}; raw p<0.05: {(lm_c.p_mwu < 0.05).sum()}; "
              f"Holm<0.05: {(lm_c.p_holm_allsizes < 0.05).sum()}; BH q<0.05: {(lm_c.q_bh_allsizes < 0.05).sum()}")
        print(lm_c.sort_values("p_mwu").head(6)[["mb", "delta_pct", "p_mwu", "p_holm_allsizes", "q_bh_allsizes"]]
              .round(4).to_string(index=False))

    # ---- STREAM curve: reported and modelled read bandwidth per kernel
    figs, axs = multi(2, (7.5, 4.8))
    ntot = 0
    x = np.arange(len(CURVE))
    for k in KERNELS:
        sub = tab[(tab.metrica == f"stream_{k}_MBps") & tab.cond.isin(CURVE)].set_index("cond").reindex(CURVE)
        ntot += int(np.nansum(sub["n"]))
        yerr = [sub["median"] - sub["ci_lo"], sub["ci_hi"] - sub["median"]]
        axs[0].errorbar(x, sub["median"], yerr=yerr, fmt="o-", ms=4, lw=1.6, capsize=2, color=COL[k], label=k)
        axs[1].plot(x, sub["read_GBps"], "o-", ms=4, lw=1.6, color=COL[k], label=k)
    for ax, yl, tt in [(axs[0], "reported GB/s (median, 95 % CI)", "STREAM as reported"),
                       (axs[1], "modelled DRAM read GB/s (incl. RFO)", "read traffic (model: copy NT, others RFO)")]:
        ax.set_xticks(x, [f"{c}\nCPU {CPUS[c]}" for c in CURVE], fontsize=7)
        ax.set_ylabel(yl, fontsize=8)
        ax.set_xlabel("threads and CPUs used (CCX0 = CPU 0-5, CCX1 = CPU 6-11)")
        ax.set_title(tt, fontsize=10)
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7, frameon=False)
    axs[1].axhline(31.5, color="0.5", lw=0.8, ls=":")
    axs[1].text(-0.2, 31.5, "31.5 (S21 per-CCX ceiling)", fontsize=7, va="bottom", ha="left", color="0.35")
    save_multi(figs, axs, ['F2h_stream_curve_reported.png', 'F2h_stream_curve_read_traffic.png'], [path], ntot, me, context="Phase 2.1d — STREAM scaling on 2 CCX × 3 cores (CPU 0-5 | 6-11), n=10 per cell")

    # ---- latency curve from CCX1 (CPU 6), idle vs STREAM 3t on CCX0
    if len(lm):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ntot = 0
        for lv, colr, lab in [("c6_idle", "0.3", "CPU 6, idle"),
                              ("c6_bgccx0", "#C44E52", "CPU 6, STREAM 3t on CCX0 (0,2,4)")]:
            g = lm[lm.livello == lv]
            sizes = sorted({float(m.split("_")[1].rstrip("MB")) for m in g.metrica})
            med = [g[g.metrica == f"latmem_{s:g}MB_ns"].valore.median() for s in sizes]
            ntot += g.run_id.nunique()
            ax.plot(sizes, med, "-", lw=1.6, color=colr, label=f"{lab} (n={g.run_id.nunique()})")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("working set (MB), random-access lat_mem_rd, stride 128 B")
        ax.set_ylabel("load latency (ns, median over runs)")
        ax.grid(color="0.92", lw=0.6)
        ax.legend(fontsize=8, frameon=False)
        ax.set_title("Phase 2.1d — memory latency from CCX1 with/without CCX0 bandwidth load", fontsize=10)
        fig.tight_layout()
        footer(fig, [path], ntot, me)
        save(fig, "F2h_latmem_load.png")


if __name__ == "__main__":
    main()
