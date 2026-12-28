#!/usr/bin/env python3
"""Phase 2.4c (review S33 I1/C1) — CPU thermal steady state at 6c/12t: stock vs UV 3500/-25 vs OC 3900/-35.

Usage: f2j_cpusoak.py SESSION [OUT_PREFIX=F2j_cpusoak] [REF_PREFIX]
   (S36-F2j-cpusoak; 8c: S39-F2k-8cbase F2k_cpusoak_S39 F2j_cpusoak / S45-F2k-8cuvmeas F2k_cpusoak_S45 F2j_cpusoak)
REF_PREFIX (review 9/11 M1): processed table of another session (e.g. the 6c S36 table); the stock arm of SESSION
(base or base8c) and every arm present in both are compared to it: plateau Tctl, PPT and bogo-ops deltas across
sessions (descriptive, confounded by boot/session and, 6c vs 8c, by the GPU idle state).
Each run: stress-ng matrixprod all-core --verify 900 s; readback (8 s under load) BEFORE the 45 C cooldown (runner
fixed after S33), so every run starts from the thermal gate. Collector 1 Hz: Tctl, software PPT power (hwmon amdgpu
power1_input, SMU-reported, not validated), VID (gpu_vddnb_mv tracks the CPU VID), clock.
Per run: Tctl at start, plateau = median of the last 60 s, slope over the last 300 s (°C/min, is it flat?),
time to reach plateau - 1 °C; same for PPT. n=3 per arm: descriptive only (minimum exact MWU p = 0.1), no p values.
Outputs: data/processed/F2j_cpusoak_runs.csv, data/processed/F2j_cpusoak_table.csv, plots/F2j_cpusoak.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import multi, save_multi, PROC, caller, footer, load_results, load_timeseries, save  # noqa: E402

ORDER = ["base", "base8c", "uv25", "oc3900"]
NAME = {"base": "stock 3500 MHz", "base8c": "stock 3500 MHz (8c)", "uv25": "UV 3500 / -25", "oc3900": "OC 3900 / -35"}
COL = {"base": "0.35", "base8c": "0.35", "uv25": "#4C72B0", "oc3900": "#DD8452"}


def main():
    me = caller()
    sess = sys.argv[1]
    outp = sys.argv[2] if len(sys.argv) > 2 else "F2j_cpusoak"
    refp = sys.argv[3] if len(sys.argv) > 3 else None
    df, path = load_results(sess)
    df["cond"] = df.livello.astype(str)
    runs = df[df.parametro.str.startswith("cpu_mp_all_")].drop_duplicates("run_id")
    inval = runs[~runs.valido]
    print(f"soak runs: {len(runs)}  invalid: {len(inval)}")
    if len(inval):
        print(inval[["run_id", "note"]].to_string(index=False))
    runs = runs[runs.valido]
    if runs.empty:
        sys.exit("no valid soak runs yet")
    ctrl = df[(df.parametro == "control") & df.valido]
    print(f"controls: n={len(ctrl)} median {ctrl.valore.median():.1f} (S33 control median 6691.9)")
    ts, _ = load_timeseries(sess)
    for c in ("t_unix", "tctl_c", "gpu_power_sw_w", "gpu_vddnb_mv", "cpu_mhz_mean", "cpu_mhz_max", "nct_cpu_c"):
        if c in ts:
            ts[c] = pd.to_numeric(ts[c], errors="coerce")
    rows, curves = [], {}
    for _, r in runs.iterrows():
        t0, t1 = float(r.t_start), float(r.t_end)
        w = ts[(ts.t_unix >= t0) & (ts.t_unix <= t1)].copy()
        w["t"] = w.t_unix - t0
        pre = ts[(ts.t_unix >= t0 - 3) & (ts.t_unix <= t0)]
        last60, last300 = w[w.t >= w.t.max() - 60], w[w.t >= w.t.max() - 300]
        plat = last60.tctl_c.median()
        reach = w[w.tctl_c >= plat - 1].t.min()
        slope = np.polyfit(last300.t / 60, last300.tctl_c, 1)[0] if len(last300) > 30 else np.nan
        curves[r.run_id] = (r.cond, w[["t", "tctl_c", "gpu_power_sw_w"]])
        rows.append({"run_id": r.run_id, "cond": r.cond, "bogo_ops_s": r.valore, "dur_s": t1 - t0,
                     "tctl_start_c": pre.tctl_c.iloc[-1] if len(pre) else np.nan, "tctl_plateau_c": plat,
                     "tctl_max_c": w.tctl_c.max(), "tctl_slope_last300_c_per_min": slope,
                     "t_to_plateau_minus1_s": reach, "ppt_plateau_w": last60.gpu_power_sw_w.median(),
                     "vid_plateau_mv": last60.gpu_vddnb_mv.median(), "cpu_mhz_max_med": w.cpu_mhz_max.median(),
                     "samples": len(w)})
    rt = pd.DataFrame(rows)
    os.makedirs(PROC, exist_ok=True)
    rt.to_csv(os.path.join(PROC, f"{outp}_runs.csv"), index=False)
    agg = rt.groupby("cond").agg(n=("run_id", "size"), tctl_start=("tctl_start_c", "median"),
                                 tctl_plateau=("tctl_plateau_c", "median"), tctl_plat_min=("tctl_plateau_c", "min"),
                                 tctl_plat_max=("tctl_plateau_c", "max"), tctl_max=("tctl_max_c", "max"),
                                 slope_c_min=("tctl_slope_last300_c_per_min", "median"),
                                 t_plat_s=("t_to_plateau_minus1_s", "median"), ppt_w=("ppt_plateau_w", "median"),
                                 vid_mv=("vid_plateau_mv", "median"), mhz=("cpu_mhz_max_med", "median"),
                                 bogo=("bogo_ops_s", "median"))
    agg = agg.reindex([c for c in ORDER if c in agg.index] + [c for c in agg.index if c not in ORDER])
    stock = next((c for c in ("base", "base8c") if c in agg.index), None)
    if stock:
        agg["d_tctl_vs_stock"] = agg.tctl_plateau - agg.loc[stock, "tctl_plateau"]
        agg["d_ppt_vs_stock"] = agg.ppt_w - agg.loc[stock, "ppt_w"]
        agg["d_bogo_pct"] = 100 * (agg.bogo / agg.loc[stock, "bogo"] - 1)
    if refp:
        ref = pd.read_csv(os.path.join(PROC, f"{refp}_table.csv"), index_col=0).dropna(subset=["n"])
        rstock = next((c for c in ("base", "base8c") if c in ref.index), None)
        for c in agg.index:
            rc = c if c in ref.index else (rstock if c == stock else None)
            if rc is None:
                continue
            agg.loc[c, "ref_cond"] = f"{refp}:{rc}"
            agg.loc[c, "d_tctl_vs_ref"] = agg.loc[c, "tctl_plateau"] - ref.loc[rc, "tctl_plateau"]
            agg.loc[c, "d_ppt_vs_ref"] = agg.loc[c, "ppt_w"] - ref.loc[rc, "ppt_w"]
            agg.loc[c, "d_bogo_vs_ref_pct"] = 100 * (agg.loc[c, "bogo"] / ref.loc[rc, "bogo"] - 1)
    agg.to_csv(os.path.join(PROC, f"{outp}_table.csv"))
    with pd.option_context("display.width", 230):
        print(rt.round(2).to_string(index=False))
        print(agg.round(2).to_string())

    figs, axs = multi(2, (7.5, 4.8))
    for rid, (c, w) in curves.items():
        for ax, col in ((axs[0], "tctl_c"), (axs[1], "gpu_power_sw_w")):
            ax.plot(w.t / 60, w[col], color=COL[c], lw=0.9, alpha=0.8)
    for c in ORDER:
        if c in agg.index and not np.isnan(agg.loc[c, "n"]):
            a = agg.loc[c]
            axs[0].plot([], [], color=COL[c], lw=2,
                        label=f"{NAME[c]}: plateau {a.tctl_plateau:.1f} °C (n={int(a.n)})")
            axs[1].plot([], [], color=COL[c], lw=2, label=f"{NAME[c]}: {a.ppt_w:.1f} W")
    axs[0].axhline(75, color="#C44E52", lw=0.8, ls="--")
    axs[0].text(0.2, 75, "abort 75 °C", color="#C44E52", fontsize=7, va="bottom")
    axs[0].set_ylabel("Tctl (°C)")
    axs[1].set_ylabel("software PPT power (W, SMU-reported, not validated)")
    axs[0].set_ylabel("CPU Tctl (°C, 1 Hz)")
    for ax, t in ((axs[0], "CPU Tctl, each line = one 900 s run"),
                  (axs[1], "SoC package PPT (includes the idle GPU, governor stopped)")):
        ax.set_xlabel("minutes since run start (after cooldown to 45 °C)")
        ax.set_title(t, fontsize=9)
        ax.grid(color="0.92", lw=0.6)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    try:
        import json
        with open(os.path.join(os.path.dirname(path), "env.json")) as f:
            nlog = json.load(f)["cpu"]["logical"]
        plat = f"{nlog // 2}c/{nlog}t"
    except Exception:  # noqa: BLE001
        plat = "?c"
    save_multi(figs, axs, [f"{outp}_tctl.png", f"{outp}_power.png"],
               [path, os.path.join(os.path.dirname(path), "timeseries.csv")], len(rt), me,
               context=f"{sess}: CPU thermal steady state at {plat}, stress-ng matrixprod all-core --verify")


if __name__ == "__main__":
    main()
