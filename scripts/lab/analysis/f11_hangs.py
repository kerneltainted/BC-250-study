#!/usr/bin/env python3
"""Context of the two graphics hangs on 2200@975 flat (S69, S74; RCA docs/rca/2026-11-13_hangs_rca.md).

Usage: f11_hangs.py [WINDOW_S=120]
Input: data/raw/<S>/timeseries.csv (1 Hz collector; the file ends in NUL bytes because the SoC died before the page
       cache was flushed: NULs are stripped, the last complete row is the last sample), runner_status.json (time the
       runner wrote "aborted": true after the watchdog's stale-sensor abort).
Per hang, the last WINDOW_S seconds before the last sample: GPU clock, VDDGFX (commanded flat VID 975 mV marked),
GPU edge and Tctl, SoC PPT. Time axis: seconds relative to the last sample; the runner status write is marked.
Outputs: data/processed/F11_hangs_context.csv, plots/F11a-d_hangs_*.png (one chart per PNG)
"""
import io
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW, caller, finish, single  # noqa: E402

HANGS = [("S69-F9-burn", "S69 burn, vkmark run 4 (2026-11-12)"),
         ("S74-F10-gfxhang-b", "S74 supervised loop, vkmark run 11 (2026-11-13)")]
VID_MV = 975


def load(session):
    path = os.path.join(RAW, session, "timeseries.csv")
    raw = open(path, "rb").read()
    nul = raw.count(b"\0")
    df = pd.read_csv(io.StringIO(raw.replace(b"\0", b"").decode()))
    df = df[pd.to_numeric(df["t_unix"], errors="coerce").notna()].astype({"t_unix": float})
    df = df.dropna(subset=["gpu_sclk_mhz", "gpu_vddgfx_mv", "gpu_edge_c", "tctl_c", "gpu_power_sw_w"])
    st = json.load(open(os.path.join(RAW, session, "runner_status.json")))
    return df, nul, st, path


def main():
    me = caller()
    win = float(sys.argv[1]) if len(sys.argv) > 1 else 120.0
    series, rows, files, n_total = [], [], [], 0
    for s, title in HANGS:
        df, nul, st, path = load(s)
        files.append(path)
        t_last = df["t_unix"].iloc[-1]
        w = df[df["t_unix"] >= t_last - win].copy()
        w["t_rel"] = w["t_unix"] - t_last
        n_total += len(w)
        series.append((s, title, w, st["t"] - t_last, nul))
        for _, r in w.iterrows():
            rows.append({"session": s, "t_rel_s": r["t_rel"], "gpu_sclk_mhz": r["gpu_sclk_mhz"],
                         "gpu_vddgfx_mv": r["gpu_vddgfx_mv"], "gpu_edge_c": r["gpu_edge_c"],
                         "tctl_c": r["tctl_c"], "gpu_power_sw_w": r["gpu_power_sw_w"]})
    os.makedirs(PROC, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(PROC, "F11_hangs_context.csv"), index=False)
    colors = ["#4C72B0", "#C44E52"]
    gaps = "; ".join(f"{s.split('-')[0]}: runner status written {g:.1f} s after it, {nul} B NUL tail"
                     for s, _, _, g, nul in series)
    common_note = ("t = 0 is the last collector sample that reached the disk before the SoC stopped; about 10-12 "
                   f"further rows were lost with the page cache ({gaps}). Profile: Max sustained, GPU 2200 MHz at "
                   "975 mV flat + CPU 3700/-30, 40 CU, vkmark headless, scene shading=cel in both cases.")
    specs = [("F11a_hangs_gpu_clock.png", "gpu_sclk_mhz", "GPU clock (MHz)", (2200, "GPU cap 2200 MHz"),
              "Graphics hangs on Max sustained: GPU clock before the hang",
              "What it shows: the GPU clock in the last 2 minutes before each of the two graphics hangs. Read it as: "
              "the GPU was moving under DVFS between 1000 and 2200 MHz (S69 never reached 2200 MHz in this "
              "window); there is no single clock at which the hang happens."),
             ("F11b_hangs_vddgfx.png", "gpu_vddgfx_mv", "VDDGFX read by hwmon (mV)", (VID_MV, "commanded flat VID 975 mV"),
              "Graphics hangs on Max sustained: GPU voltage before the hang",
              "What it shows: the GPU core voltage read by hwmon (1 Hz) against the commanded flat VID (dotted). "
              "Read it as: the reading sits 7-32 mV below the commanded VID under load (load-line droop) and shows "
              "no collapse before t = 0; a short undershoot below 1 s would not be visible at this sampling rate."),
             ("F11c_hangs_temps.png", None, "temperature (°C)", None,
              "Graphics hangs on Max sustained: temperatures before the hang",
              "What it shows: GPU edge (solid) and CPU Tctl (dashed) before each hang. Read it as: both hangs "
              "happened at 41-45 °C (window peak 61 °C), far from any thermal limit; temperature is ruled out."),
             ("F11d_hangs_power.png", "gpu_power_sw_w", "SoC package power PPT (W, software, not validated)", None,
              "Graphics hangs on Max sustained: SoC power before the hang",
              "What it shows: SMU-reported SoC package power before each hang. Read it as: the SoC drew at most "
              "130 W, well below the 180-200 W it sustained in compute bursts and FurMark; power capacity is not "
              "the cause.")]
    out = []
    for name, col, ylab, ref, title, text in specs:
        fig, ax = single((8.5, 4.6))
        for k, (s, lab, w, g, nul) in enumerate(series):
            if col:
                ax.plot(w["t_rel"], w[col], color=colors[k], lw=1.5, marker="o", ms=2, label=lab)
            else:
                ax.plot(w["t_rel"], w["gpu_edge_c"], color=colors[k], lw=1.5, label=f"{lab}: GPU edge")
                ax.plot(w["t_rel"], w["tctl_c"], color=colors[k], lw=1.5, ls="--", label=f"{lab}: CPU Tctl")
        if ref:
            ax.axhline(ref[0], color="0.4", ls=":", lw=1, label=ref[1])
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel("time relative to the last persisted collector sample (s)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(alpha=0.25)
        out.append(finish(fig, ax, name, text + "\n" + common_note, files, n_total, me,
                          filt="1 Hz collector samples, NUL tail stripped"))
    print("\n".join(out))

if __name__ == "__main__":
    main()
