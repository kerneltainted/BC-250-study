#!/usr/bin/env python3
"""Phase 4 (review C3) — combined CPU+GPU load: thermal plateau per profile on 8c/16t + 8 GB.

Usage: f4_combo.py SESSION [OUT_PREFIX=F4_combo] [ABORT_C=75] [GATE_C=70]
   e.g. f4_combo.py S55a-F4-comboprequal F4_comboprequal   (600 s x1 per arm, gate < 70 C for the 3600 s soaks)
        f4_combo.py S55-F4-combo F4_combo                  (3600 s soaks)
bench combo = stress-ng matrixprod on all 16 CPUs with --verify + memtest_vulkan on the GPU, concurrently.
Arms: base = Stock-community 8c; eff = CPU 3500/-25 + GPU capped 1500@750 40 CU; bal = CPU 3500/-25 + GPU 1850@850
40 CU; max = CPU 3500/-25 + GPU 2000@900 40 CU flat curve ('Massimo sostenuto', CPU fallback after S54).
Collector 1 Hz inside each run window (t_start + 2 .. t_end - 1). Per run: Tctl and GPU edge at start, plateau =
median of the last 60 s, max, slope over the last 300 s (or last half of the run if shorter) in C/min, linear
extrapolation of the time to 70 C and 75 C from that slope (only if the slope is > 0.01 C/min; an upper-bound style
indicator, not a prediction: plateaus are concave), SoC PPT median (software, SMU-reported, not validated), CPU
effective clock (/proc/cpuinfo mean), GPU sclk and VDDGFX medians, validity (stress-ng --verify + memtest_vulkan).
n = 1-3 per arm: descriptive only, no p values.
Outputs: data/processed/<OUT>_runs.csv, plots/<OUT>.png
"""
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import multi, save_multi, PROC, caller, footer, load_results, load_timeseries, save  # noqa: E402

ORDER = ["base", "eff", "bal", "max", "maxuv"]
NAME = {"base": "Stock-community", "eff": "Efficient (1500@750)", "bal": "Balanced (1850@850)",
        "max": "Max sustained (2000@900 flat)", "maxuv": "Max sustained, CPU 3500/-25 (GPU 2200@975 flat)"}
COL = {"base": "0.35", "eff": "#4C72B0", "bal": "#55A868", "max": "#DD8452", "maxuv": "#8172B3"}


def slope(t, y):
    if len(t) < 10:
        return np.nan
    return np.polyfit(t, y, 1)[0] * 60.0


def main():
    me = caller()
    sess = sys.argv[1]
    outp = sys.argv[2] if len(sys.argv) > 2 else "F4_combo"
    # watchdog abort / gate in force for the session: 75 / 70 C until 2026-11-11 11:16, then 80 / 75 C (user decision)
    abort_c = float(sys.argv[3]) if len(sys.argv) > 3 else 75.0
    gate_c = float(sys.argv[4]) if len(sys.argv) > 4 else 70.0
    # SESSION may be a comma-separated list (S65 + S66: the two CPU variants of Max sustained in one figure)
    parts = [load_results(x) for x in sess.split(",")]
    df, path = pd.concat([d for d, _ in parts], ignore_index=True), ", ".join(os.path.relpath(pt, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")) for _, pt in parts)
    ts = pd.concat([load_timeseries(x)[0] for x in sess.split(",")], ignore_index=True)
    runs = df[df.bench == "combo"].copy()
    runs["arm"] = runs.run_id.str.extract(r"(base|eff|bal|maxuv|max)-combo")[0]
    if runs.livello.astype(str).str.contains("massimo-oc|max-sustained-oc|max-sustained-uv").any():   # S59: revised Max sustained (2026-11-11)
        NAME["max"] = "Max sustained OC (CPU 3700/-30, GPU 2200@975 flat)"
    valid = runs.groupby("run_id").valido.all()
    runs = runs.drop_duplicates("run_id")
    rows, traces = [], {}
    for r in runs.itertuples():
        w = ts[(ts.t_unix >= float(r.t_start) + 2) & (ts.t_unix <= float(r.t_end) - 1)].copy()
        if len(w) < 30:
            continue
        w["t"] = w.t_unix - w.t_unix.iloc[0]
        dur = w.t.iloc[-1]
        last = w[w.t >= dur - 60]
        tail = w[w.t >= dur - min(300, dur / 2)]
        row = {"run_id": r.run_id, "arm": r.arm, "valid": bool(valid[r.run_id]), "dur_s": round(dur),
               "n_s": len(w)}
        for c, k in (("tctl_c", "tctl"), ("gpu_edge_c", "gpu")):
            row[f"{k}_start"] = w[c].iloc[:5].median()
            row[f"{k}_plateau"] = last[c].median()
            row[f"{k}_max"] = w[c].max()
            row[f"{k}_slope_c_min"] = slope(tail.t.to_numpy(), tail[c].to_numpy())
        s = row["tctl_slope_c_min"]
        for lim in (70, 75):
            row[f"tctl_min_to_{lim}"] = ((lim - row["tctl_plateau"]) / s) if s > 0.01 and row["tctl_plateau"] < lim \
                else (0.0 if row["tctl_plateau"] >= lim else np.inf)
        row["ppt_w"] = last.gpu_power_sw_w.median()
        row["cpu_mhz"] = last.cpu_mhz_mean.median()
        row["gpu_sclk"] = last.gpu_sclk_mhz.median()
        row["gpu_vddgfx"] = last.gpu_vddgfx_mv.median()
        row["gate_lt70"] = bool(row["tctl_max"] < 70 and row["gpu_max"] < 70)
        row[f"gate_lt{gate_c:.0f}"] = bool(row["tctl_max"] < gate_c and row["gpu_max"] < gate_c)
        rows.append(row)
        mismatch = "readback mismatch" in str(r.note)
        row["state_verified"] = not mismatch
        traces[r.run_id] = (r.arm + ("_nv" if mismatch else ""), w)
    tab = pd.DataFrame(rows)
    tab["_o"] = tab.arm.map({a: i for i, a in enumerate(ORDER)})
    tab = tab.sort_values(["_o", "run_id"]).drop(columns="_o")
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, f"{outp}_runs.csv"), index=False)
    with pd.option_context("display.width", 250):
        print(tab.to_string(index=False, float_format=lambda f: f"{f:.4g}"))

    figs, axs = multi(3, (7.5, 4.8))
    seen = set()
    smooth = [False]
    for rid, (arm, w) in sorted(traces.items(), key=lambda kv: ORDER.index(kv[1][0].split("_")[0])):
        a0 = arm.split("_")[0]
        name = NAME.get(a0, a0) + (" - state NOT verified (readback failed)" if arm.endswith("_nv") else "")
        lab = name if arm not in seen else None
        seen.add(arm)
        ls = ":" if arm.endswith("_nv") else "-"
        axs[0].plot(w.t / 60, w.tctl_c, color=COL.get(a0, "k"), lw=1, ls=ls, label=lab)
        axs[1].plot(w.t / 60, w.gpu_edge_c, color=COL.get(a0, "k"), lw=1, ls=ls)
        if w.t.iloc[-1] > 900:   # long soaks: raw 1 Hz PPT is unreadable when overlaid -> faint raw + 60 s median
            axs[2].plot(w.t / 60, w.gpu_power_sw_w, color=COL.get(a0, "k"), lw=.5, alpha=.18)
            axs[2].plot(w.t / 60, w.gpu_power_sw_w.rolling(60, center=True, min_periods=30).median(),
                        color=COL.get(a0, "k"), lw=1.4, ls=ls)
            smooth[0] = True
        else:
            axs[2].plot(w.t / 60, w.gpu_power_sw_w, color=COL.get(a0, "k"), lw=1, ls=ls)
    for ax, yl, tt in zip(axs, ("CPU Tctl (°C, 1 Hz)", "GPU edge temperature (°C, 1 Hz)",
                                "SoC package PPT, software, not validated (W)"),
                          ("CPU temperature", "GPU temperature", "SoC package power")):
        ax.set_title(tt, fontsize=9)
        ax.set_xlabel("time in run (min)")
        ax.set_ylabel(yl)
        ax.grid(color="0.92", lw=.6)
    for ax in axs[:2]:
        ax.axhline(gate_c, color="0.5", ls="--", lw=.8)
        ax.axhline(abort_c, color="#C44E52", ls="-", lw=.8)
        ax.text(0.01, abort_c + 0.3, f"abort {abort_c:.0f} °C", color="#C44E52", fontsize=7,
                transform=ax.get_yaxis_transform())
        ax.text(0.01, gate_c + 0.3, f"gate {gate_c:.0f} °C", color="0.4", fontsize=7, transform=ax.get_yaxis_transform())
    axs[0].legend(fontsize=7, frameon=False, loc="lower right")
    filt = ("all combo runs shown (validity per run in the CSV); dips = memtest_vulkan standard-test -> extended-test "
            "switch (GPU idle ~15-20 s)")
    if smooth[0]:
        filt += "; PPT panel: faint = raw 1 Hz, bold = centred 60 s rolling median (temperatures unsmoothed)"
    print("\n".join(save_multi(figs, axs, [f"{outp}_tctl.png", f"{outp}_edge.png", f"{outp}_power.png"], [path],
                               len(tab), me, filt=filt, shared_legend=True,
                               context=f"Combined CPU+GPU load (stress-ng matrixprod 16t --verify + memtest_vulkan), {sess}")))


if __name__ == "__main__":
    main()
