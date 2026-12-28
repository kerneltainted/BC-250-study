#!/usr/bin/env python3
"""Phase 2.4a — CPU stock vs undervolt (scale -35, 949 mV under load) at 3500 MHz, n=10 per cell.

Usage: f2j_uvmeas.py SESSION   (S27-F2j-uvmeas)
Outputs: data/processed/F2j_uvmeas_table.csv, plots/F2j_uvmeas_effects.png, plots/F2j_uvmeas_temp.png
GPU governor stopped for the whole session (GPU 1500 MHz firmware) in both arms. Readback before every
cell: SMU CPU VID under a 12-thread load inside the declared window (base 1110-1175 mV, uv35 930-970 mV).
Temperature: collector Tctl (1 Hz) within each run window, trimmed 2 s / 1 s; per-run median and max.
No wall power meter: the expected gain of an undervolt at equal clock is power/temperature, of which only
temperature is measured here.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PROC, adjust, caller, compare_two, effects_figure, footer, load_results,  # noqa: E402
                    load_timeseries, save, summarize)

ORDER = ["base", "uv35"]
COL = {"base": "0.35", "uv35": "#4C72B0"}
THROUGHPUT = ["cpu_bogo_ops_s", "sysbench_cpu_events_s", "7z_total_mips", "stream_triad_MBps"]
BENCH_ORDER = ["cpu_mp_1t", "cpu_mp_all", "sysbench_6t", "7z_all", "stream_6t"]


def run_temps(v, sess):
    ts, _ = load_timeseries(sess)
    for c in ("t_unix", "tctl_c", "cpu_mhz_mean"):
        ts[c] = pd.to_numeric(ts[c], errors="coerce")
    out = []
    for rid, g in v.groupby("run_id"):
        t0, t1 = g.t_start.iloc[0], g.t_end.iloc[0]
        w = ts[(ts.t_unix >= t0 + 2) & (ts.t_unix <= t1 - 1)]
        if len(w):
            out.append({"run_id": rid, "parametro": g.parametro.iloc[0], "cond": g.cond.iloc[0],
                        "tctl_med_c": w.tctl_c.median(), "tctl_max_c": w.tctl_c.max(),
                        "cpu_mhz_mean": w.cpu_mhz_mean.median(), "samples": len(w)})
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
        if met not in THROUGHPUT + ["7z_compress_rating_mips", "7z_decompress_rating_mips"]:
            continue
        xb, xu = g[g.cond == "base"].valore, g[g.cond == "uv35"].valore
        for c, x in (("base", xb), ("uv35", xu)):
            if len(x):
                r = {"parametro": par, "metrica": met, "cond": c, **summarize(x)}
                if c == "uv35" and len(xb):
                    r.update(compare_two(xb, xu))
                rows.append(r)
    tab = pd.DataFrame(rows)
    for c in ("delta_pct", "delta_ci_lo", "delta_ci_hi", "hl_shift", "p_mwu"):
        if c not in tab:
            tab[c] = np.nan
    tab = adjust(tab)

    tmp = run_temps(v, sess)
    trows = []
    for par, g in tmp.groupby("parametro"):
        for m in ("tctl_med_c", "tctl_max_c"):
            xb, xu = g[g.cond == "base"][m], g[g.cond == "uv35"][m]
            if len(xb) and len(xu):
                cmp = compare_two(xb, xu)
                trows.append({"parametro": par, "metrica": m, "cond": "uv35", **summarize(xu),
                              "base_median": xb.median(), "hl_shift": cmp.get("hl_shift", np.nan),
                              "p_mwu": cmp.get("p_mwu", np.nan)})
    ttab = pd.DataFrame(trows)
    os.makedirs(PROC, exist_ok=True)
    pd.concat([tab, ttab], ignore_index=True).to_csv(os.path.join(PROC, "F2j_uvmeas_table.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        cols = ["parametro", "metrica", "n", "median", "delta_pct", "delta_ci_lo", "delta_ci_hi", "p_mwu", "p_holm"]
        print(tab[tab.cond == "uv35"].reindex(columns=cols).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        print(ttab.reindex(columns=["parametro", "metrica", "n", "base_median", "median", "hl_shift", "p_mwu"])
              .round(3).to_string(index=False))

    keys = [(p, m) for p in BENCH_ORDER for m in THROUGHPUT + ["7z_compress_rating_mips"]
            if len(tab[(tab.parametro == p) & (tab.metrica == m)])]
    fig, ntot = effects_figure(tab, keys, [("uv35", "undervolt scale -35 (949 vs ~1140 mV)", COL["uv35"])],
                               "Phase 2.4a — CPU undervolt at 3500 MHz vs stock, throughput",
                               "% vs stock (median)")
    footer(fig, [path], ntot, me)
    save(fig, "F2j_uvmeas_effects.png")

    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    w = 0.3
    benches = [b for b in BENCH_ORDER if (tmp.parametro == b).any()]  # STREAM runs are shorter than the window
    for k, c in enumerate(ORDER):
        for j, par in enumerate(benches):
            y = tmp[(tmp.cond == c) & (tmp.parametro == par)].tctl_max_c.to_numpy()
            if not len(y):
                continue
            x = j + (k - 0.5) * w
            ax.scatter(np.full(len(y), x) + (np.random.default_rng(j * 7 + k).random(len(y)) - .5) * w * .5, y,
                       s=12, color=COL[c], alpha=.6, lw=0, label=f"{c} (n/cell={len(y)})" if j == 0 else None)
            ax.hlines(np.median(y), x - w * .4, x + w * .4, color="k", lw=1.2)
    ax.set_xticks(range(len(benches)), benches, fontsize=8)
    ax.set_ylabel("Tctl max during run (°C)")
    ax.set_xlabel("benchmark (dots = runs, black bar = median)")
    ax.grid(axis="y", color="0.92", lw=0.6)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("CPU temperature per run: stock vs undervolt (AIO, ambient ~17 °C)", fontsize=10, pad=22)
    fig.tight_layout()
    footer(fig, [path, os.path.join(os.path.dirname(path), "timeseries.csv")], len(tmp), me)
    save(fig, "F2j_uvmeas_temp.png")


if __name__ == "__main__":
    main()
