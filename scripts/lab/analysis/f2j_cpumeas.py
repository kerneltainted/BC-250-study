#!/usr/bin/env python3
"""Phase 2.4b — CPU stock vs UV 3500/-25 vs OC 3900/-35, n=10 per cell, interleaved (S33).

Usage: f2j_cpumeas.py SESSION   (S33-F2j-cpumeas)
Outputs: data/processed/F2j_cpumeas_table.csv, plots/F2j_cpumeas_effects.png, plots/F2j_cpumeas_temp.png
GPU governor stopped for the whole session (GPU 1500 MHz firmware). Readback before every cell: SMU CPU VID
(commanded SVI2 code, not a measured die voltage) under a 12-thread load inside the declared window
(base 1130-1150, uv25 977-997, oc3900 1152-1172 mV). Effects: ratio of medians vs base with bootstrap 95 % CI,
Mann-Whitney p, Holm within each arm on the primary metrics.
Temperature: collector Tctl (1 Hz) inside each run window, trimmed 2 s / 1 s; per-run median and max.
soak600 cells: the runner killed them at 120 s (fixed stress-ng guard, bug fixed after S33), so they are
invalid as throughput runs; their first ~120 s of all-core matrixprod are still used for Tctl (labelled
"soak, first 120 s", NOT steady state).
No wall power meter: power is not reported.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (multi, save_multi, PROC, adjust, caller, compare_two, effects_figure, footer, load_results,  # noqa: E402
                    load_timeseries, save, summarize)

ORDER = ["base", "uv25", "oc3900"]
COL = {"base": "0.35", "uv25": "#4C72B0", "oc3900": "#DD8452"}
LABEL = {"uv25": "UV 3500 MHz scale -25 (VID 987 mV commanded, 12t load)",
         "oc3900": "OC 3900 MHz scale -35 (VID 1162 mV commanded, 12t load)"}
THROUGHPUT = ["cpu_bogo_ops_s", "sysbench_cpu_events_s", "7z_total_mips", "stream_triad_MBps"]
EXTRA = ["7z_compress_rating_mips", "7z_decompress_rating_mips", "stream_copy_MBps"]
BENCH_ORDER = ["cpu_mp_1t", "cpu_mp_all", "sysbench_6t", "7z_all", "stream_6t", "cpu_mp_all_600s"]


TARGET_MHZ = {"base": 3493, "uv25": 3493, "oc3900": 3893}   # collector cpu_mhz (APERF/MPERF based) at 3500/3900
VID_OK = {"base": (1100, 1150), "uv25": (960, 1000), "oc3900": (1120, 1175)}  # hwmon VID median, any load


def run_temps(runs, sess):
    """Per run: Tctl at start / median / max, software PPT power, VID and clock from the 1 Hz collector."""
    ts, _ = load_timeseries(sess)
    for c in ("t_unix", "tctl_c", "cpu_mhz_mean", "cpu_mhz_max", "gpu_power_sw_w", "gpu_vddnb_mv"):
        ts[c] = pd.to_numeric(ts[c], errors="coerce")
    out = []
    for rid, g in runs.groupby("run_id"):
        t0, t1 = float(g.t_start.iloc[0]), float(g.t_end.iloc[0])
        w = ts[(ts.t_unix >= t0 + 2) & (ts.t_unix <= t1 - 1)]
        pre = ts[(ts.t_unix >= t0 - 1.5) & (ts.t_unix <= t0 + 0.5)]
        if len(w):
            out.append({"run_id": rid, "parametro": g.parametro.iloc[0], "cond": g.cond.iloc[0], "t_start": t0,
                        "tctl_start_c": pre.tctl_c.iloc[-1] if len(pre) else np.nan,
                        "tctl_med_c": w.tctl_c.median(), "tctl_max_c": w.tctl_c.max(),
                        "t_of_max_s": w.t_unix.iloc[int(np.argmax(w.tctl_c.to_numpy()))] - t0,
                        "ppt_w": w.gpu_power_sw_w.median(), "vid_med_mv": w.gpu_vddnb_mv.median(),
                        "cpu_mhz_mean": w.cpu_mhz_mean.median(), "cpu_mhz_max": w.cpu_mhz_max.max(),
                        "dur_s": t1 - t0, "samples": len(w)})
    return pd.DataFrame(out)


def main():
    me = caller()
    sess = sys.argv[1]
    df, path = load_results(sess)
    df["cond"] = df.livello.astype(str)
    inval = df[~df.valido].drop_duplicates("run_id")
    print(f"valid runs: {df[df.valido].run_id.nunique()}  invalid: {len(inval)}")
    if len(inval):
        print(inval[["run_id", "note"]].to_string(index=False))
    v = df[df.valido & (df.parametro != "control") & ~df.metrica.str.endswith("_sd")].copy()

    rows = []
    for (par, met), g in v.groupby(["parametro", "metrica"]):
        if met not in THROUGHPUT + EXTRA:
            continue
        xb = g[g.cond == "base"].valore
        for c in ORDER:
            x = g[g.cond == c].valore
            if len(x):
                r = {"parametro": par, "metrica": met, "cond": c, **summarize(x)}
                if c != "base" and len(xb):
                    r.update(compare_two(xb, x))
                rows.append(r)
    tab = pd.DataFrame(rows)
    for c in ("delta_pct", "delta_ci_lo", "delta_ci_hi", "hl_shift", "p_mwu"):
        if c not in tab:
            tab[c] = np.nan
    tab = adjust(tab)

    # per-run collector data: valid runs + the truncated soak runs (Tctl only); previous run's condition
    allruns = df.drop_duplicates("run_id").sort_values("t_start")
    allruns["cond_eff"] = allruns.cond.where(allruns.cond.isin(ORDER), "base")  # controls run at stock
    prev = dict(zip(allruns.run_id, allruns.cond_eff.shift(1)))
    soak = df[df.parametro == "cpu_mp_all_600s"].drop_duplicates("run_id")
    tmp = run_temps(pd.concat([v.drop_duplicates("run_id"), soak]), sess)
    tmp["prev_cond"] = tmp.run_id.map(prev)
    tmp["source_valid"] = tmp.parametro != "cpu_mp_all_600s"
    # post-run check from the collector (review S33 C1): clock at target and VID inside the arm's range
    tmp["clk_ok"] = (tmp.cpu_mhz_max - tmp.cond.map(TARGET_MHZ)).abs() <= 30
    tmp["vid_ok"] = tmp.apply(lambda r: VID_OK[r.cond][0] <= r.vid_med_mv <= VID_OK[r.cond][1], axis=1)
    bad = tmp[~(tmp.clk_ok & tmp.vid_ok)]
    print(f"post-run collector check: {len(tmp) - len(bad)}/{len(tmp)} ok")
    if len(bad):
        print(bad[["run_id", "cond", "cpu_mhz_max", "vid_med_mv"]].to_string(index=False))
    tmp.to_csv(os.path.join(PROC, "F2j_cpumeas_runs.csv"), index=False)

    # thermal / power claims (review S33 C1): ONE stimulus = 8 s readback (matrixprod 12t) + 20 s cpu_mp_all;
    # Tctl of the other benches is the readback residue (max at the first sample) and is not a claim.
    trows = []
    for par in ("cpu_mp_all", "cpu_mp_1t", "cpu_mp_all_600s"):
        g = tmp[tmp.parametro == par]
        mets = ["tctl_max_c", "tctl_start_c", "ppt_w"] if par != "cpu_mp_1t" else ["ppt_w"]
        for m in mets:
            xb = g[g.cond == "base"][m]
            for c in ORDER[1:]:
                x = g[g.cond == c][m]
                if not (len(xb) and len(x)):
                    continue
                r = {"parametro": par, "metrica": m, "cond": c, **summarize(x), "base_median": xb.median(),
                     "source_valid": bool(g.source_valid.iloc[0]),
                     "window_s": 120 if par == "cpu_mp_all_600s" else 20}
                if len(x) >= 5 and len(xb) >= 5:  # no p for 3 vs 3 (minimum exact p = 0.1)
                    cmp = compare_two(xb, x)
                    r.update(hl_shift=cmp.get("hl_shift", np.nan), p_mwu=cmp.get("p_mwu", np.nan))
                else:
                    r.update(hl_shift=float(np.median(x) - np.median(xb)), p_mwu=np.nan,
                             note="first 120 s of killed 600 s runs; invalid; Tctl/PPT only; descriptive")
                trows.append(r)
    # carry-over (review S33 I3): UV runs preceded by OC vs by base / same arm
    for par in ("cpu_mp_all",):
        g = tmp[(tmp.parametro == par) & (tmp.cond == "uv25")]
        for lab, sel in (("after_oc", g.prev_cond == "oc3900"), ("not_after_oc", g.prev_cond != "oc3900")):
            if sel.any():
                trows.append({"parametro": par, "metrica": f"tctl_max_c_{lab}", "cond": "uv25",
                              **summarize(g[sel].tctl_max_c), "source_valid": True, "window_s": 20})
    ttab = pd.DataFrame(trows)
    pd.concat([tab, ttab], ignore_index=True).to_csv(os.path.join(PROC, "F2j_cpumeas_table.csv"), index=False)
    with pd.option_context("display.width", 230, "display.max_rows", 200):
        cols = ["parametro", "metrica", "cond", "n", "median", "delta_pct", "delta_ci_lo", "delta_ci_hi",
                "p_mwu", "p_holm"]
        print(tab[tab.cond != "base"].reindex(columns=cols).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        print(ttab.reindex(columns=["parametro", "metrica", "cond", "n", "base_median", "median", "ci_lo", "ci_hi",
                                    "hl_shift", "p_mwu", "source_valid"]).round(3).to_string(index=False))
        print(tmp.groupby(["parametro", "cond"]).agg(n=("run_id", "size"), t_max=("t_of_max_s", "median"),
                                                      start=("tctl_start_c", "median"), mx=("tctl_max_c", "median"),
                                                      mhz=("cpu_mhz_mean", "median")).round(1).to_string())
    os.makedirs(PROC, exist_ok=True)

    keys = [(p, m) for p in BENCH_ORDER for m in THROUGHPUT + ["7z_compress_rating_mips"]
            if len(tab[(tab.parametro == p) & (tab.metrica == m)])]
    fig, ntot = effects_figure(tab, keys, [(c, LABEL[c], COL[c]) for c in ORDER[1:]],
                               "Phase 2.4b — CPU UV and OC vs stock (3500 MHz, ~1140 mV), throughput, 6c/12t",
                               "% vs stock (median)")
    footer(fig, [path], "10 per cell, 150 runs (5 benches x 3 arms)", me)
    save(fig, "F2j_cpumeas_effects.png")

    figs, axs = multi(3, (7.5, 4.8))
    panels = [("cpu_mp_all", "tctl_max_c", "Tctl max (°C)",
               "Tctl after 8 s readback + 20 s\nmatrixprod 12t (n=10/arm)"),
              ("cpu_mp_all", "ppt_w", "software PPT power, median (W)",
               "SMU PPT power (not validated),\nsame runs (n=10/arm)"),
              ("cpu_mp_all_600s", "tctl_max_c", "Tctl max (°C)",
               "first 120 s of killed 600 s runs\n(invalid runs, Tctl only, n=3/arm)")]
    names = {"base": "stock", "uv25": "UV -25", "oc3900": "OC 3900"}
    for ax, (par, m, yl, ttl) in zip(axs, panels):
        for k, c in enumerate(ORDER):
            g = tmp[(tmp.cond == c) & (tmp.parametro == par)]
            y = g[m].to_numpy()
            if not len(y):
                continue
            jit = (np.random.default_rng(k + len(m)).random(len(y)) - .5) * .25
            after_oc = (g.prev_cond == "oc3900").to_numpy() & (c == "uv25")
            ax.scatter((k + jit)[~after_oc], y[~after_oc], s=16, color=COL[c], alpha=.75, lw=0)
            if after_oc.any():
                ax.scatter((k + jit)[after_oc], y[after_oc], s=16, facecolor="none", edgecolor=COL[c], lw=1,
                           label="UV run right after an OC run")
            q1, q2, q3 = np.percentile(y, [25, 50, 75])
            ax.errorbar(k + .28, q2, yerr=[[q2 - q1], [q3 - q2]], fmt="_", color="k", ms=10, capsize=2, lw=1)
        ax.set_xticks(range(3), [names[c] for c in ORDER], fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.set_xlabel("CPU operating point (dots = runs, black bar = median, IQR)")
        ax.set_title(ttl, fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="0.92", lw=0.6)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    save_multi(figs, axs, ['F2j_cpumeas_tctl.png', 'F2j_cpumeas_power.png', 'F2j_cpumeas_tctl_600s.png'], [path, os.path.join(os.path.dirname(path), "timeseries.csv")], "10/arm (a, b), 3/arm (c)", me,
           filt="valido==true + 9 invalid soak runs in (c), Tctl only, first 120 s", context="CPU temperature and software power: stock vs UV vs OC, 6c/12t (not steady state)")


if __name__ == "__main__":
    main()
