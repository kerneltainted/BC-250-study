#!/usr/bin/env python3
"""FurMark worst cases (operator present, 2026-11-13): S76 FurMark alone on Stock-community and on 2000@900 flat (240 s
each), S78 staged CPU all-core + FurMark (600 s: CPU alone 120 s, + FurMark at 1850@850 flat, then 2000@900 flat).

Usage: f12_furmark.py
Input: data/raw/S76-furmark/{timeseries.csv, furmark/<tag>/t_start|t_end}, data/raw/S78-furmark-combo/
       {timeseries.csv, furmark_combo/steps.log, furmark_combo/stress.log}. 1 Hz collector.
Per run/stage: max Tctl / GPU edge / board sensors, median and max SoC PPT, median GPU clock and VDDGFX, median CPU
effective clock, over the stage (S78 stage C split at the CPU clamp). Detects the CPU clamp (cpu_mhz_mean < 1000
while stress-ng runs).
Outputs: data/processed/F12_furmark_stages.csv, plots/F12a-e_furmark_*.png (one chart per PNG)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW, caller, finish, single  # noqa: E402


def ts(session):
    p = os.path.join(RAW, session, "timeseries.csv")
    df = pd.read_csv(p)
    return df[pd.to_numeric(df["t_unix"], errors="coerce").notna()].astype({"t_unix": float}), p


def tfile(session, tag, name):
    return float(open(os.path.join(RAW, session, "furmark", tag, name)).read().strip())


def stats(w, label):
    return {"stage": label, "n_s": len(w), "tctl_max": w["tctl_c"].max(), "edge_max": w["gpu_edge_c"].max(),
            "board_t1_max": w["board_t1_c"].max(), "board_t3_max": w["board_t3_c"].max(),
            "ppt_median": w["gpu_power_sw_w"].median(), "ppt_max": w["gpu_power_sw_w"].max(),
            "gpu_mhz_median": w["gpu_sclk_mhz"].median(), "vddgfx_median": w["gpu_vddgfx_mv"].median(),
            "vddgfx_min": w["gpu_vddgfx_mv"].min(), "vddnb_median": w["gpu_vddnb_mv"].median(),
            "cpu_mhz_median": w["cpu_mhz_mean"].median(),
            "tctl_end": w["tctl_c"].iloc[-1], "tctl_slope_last60_c_per_min":
                np.polyfit(w["t_unix"].iloc[-60:], w["tctl_c"].iloc[-60:], 1)[0] * 60 if len(w) >= 60 else np.nan}


def main():
    me = caller()
    rows, panels, files = [], [], []
    df76, p76 = ts("S76-furmark")
    files.append(p76)
    for tag, label in (("stock", "S76 FurMark alone,\nStock-community (GPU 1850, default curve)"),
                       ("gfx2000", "S76 FurMark alone,\nCPU 3500/-25 + GPU 2000@900 flat")):
        a, b = tfile("S76-furmark", tag, "t_start"), tfile("S76-furmark", tag, "t_end")
        w = df76[(df76["t_unix"] >= a - 30) & (df76["t_unix"] <= b + 30)].copy()
        w["t_rel"] = w["t_unix"] - a
        inside = w[(w["t_rel"] >= 0) & (w["t_rel"] <= b - a)]
        rows.append(dict(session="S76", **stats(inside, tag)))
        panels.append((label, w, [(0, "start"), (b - a, "end")]))
    df78, p78 = ts("S78-furmark-combo")
    files.append(p78)
    steps = [ln.split(" ", 1) for ln in open(os.path.join(RAW, "S78-furmark-combo", "furmark_combo", "steps.log"))]
    t = {s.strip().split(":")[0]: float(x) for x, s in steps}
    t0, tb, tc, te = t["stage A"], t["stage B"], t["stage C"], t["completed"]
    w = df78[(df78["t_unix"] >= t0 - 30) & (df78["t_unix"] <= te + 30)].copy()
    w["t_rel"] = w["t_unix"] - t0
    c = w[(w["t_unix"] >= tc + 10) & (w["t_unix"] <= te)]
    clamp = c[c["cpu_mhz_mean"] < 1000]
    t_clamp = clamp["t_unix"].iloc[0] if len(clamp) else None
    for lab, a, b in (("A: CPU alone", t0, tb), ("B: + FurMark 1850@850 flat", tb, tc),
                      ("C1: FurMark 2000@900 flat, before clamp", tc + 10, t_clamp or te),
                      ("C2: after CPU clamp", t_clamp or te, te)):
        seg = w[(w["t_unix"] >= a) & (w["t_unix"] < b)]
        if len(seg):
            rows.append(dict(session="S78", **stats(seg, lab)))
    marks = [(0, "A"), (tb - t0, "B"), (tc - t0, "C")] + ([(t_clamp - t0, "CPU clamp")] if t_clamp else [])
    panels.append(("S78 staged worst case: CPU all-core (3500/-25, stress-ng --verify) + FurMark\nA: CPU alone, B: + FurMark at 1850@850 flat, C: FurMark at 2000@900 flat", w, marks))
    tab = pd.DataFrame(rows)
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F12_furmark_stages.csv"), index=False)
    print(tab.round(1).to_string(index=False))

    files_n = sum(len(p[1]) for p in panels)
    s76 = panels[:2]
    lab76 = {0: "S76 FurMark alone, Stock-community", 1: "S76 FurMark alone, Graphics point (2000@900 flat)"}
    col76 = {0: "#4C72B0", 1: "#DD8452"}
    w78, marks78 = panels[2][1], panels[2][2]
    out = []

    def stage_marks(ax, marks, y_text):
        for x, lab in marks:
            ax.axvline(x, color="0.3", lw=0.8, ls="--" if lab == "CPU clamp" else "-")
            ax.text(x + 4, y_text, lab, fontsize=7, color="0.2", va="bottom")

    # (a) S76 temperatures: FurMark alone on two GPU points
    fig, ax = single((8.5, 4.8))
    for j, (_, w, _) in enumerate(s76):
        ax.plot(w["t_rel"], w["tctl_c"], color=col76[j], lw=1.4, label=f"{lab76[j]}: CPU Tctl")
        ax.plot(w["t_rel"], w["gpu_edge_c"], color=col76[j], lw=1.4, ls="--", label=f"{lab76[j]}: GPU edge")
    ax.axhline(80, color="#C44E52", lw=1, ls=":", label="watchdog abort threshold (80 °C)")
    ax.axvline(0, color="0.3", lw=0.8)
    ax.axvline(240, color="0.3", lw=0.8)
    ax.set_ylim(25, 88)
    ax.set_xlabel("time from FurMark start (s)")
    ax.set_ylabel("temperature (°C)")
    ax.set_title("FurMark alone (240 s, 1920x1080): CPU and GPU temperatures")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.25)
    out.append(finish(fig, ax, "F12a_furmark_alone_temps.png",
        "What it shows: CPU Tctl (solid) and GPU edge (dashed) temperatures while FurMark runs alone for 240 s "
        "(vertical lines: start and end), once on Stock-community and once on the Graphics point (CPU 3500/-25, "
        "GPU 2000 MHz at 900 mV flat). Read it as: neither run approaches the 80 °C abort threshold; the 2000 MHz "
        "point runs a few degrees warmer than stock. Ambient not measured; n = 1 run per point.",
        files[:1], len(s76[0][1]) + len(s76[1][1]), me, filt="1 Hz collector samples"))

    # (b) S78 temperatures: staged CPU + FurMark
    fig, ax = single((9, 4.8))
    ax.plot(w78["t_rel"], w78["tctl_c"], color="#55A868", lw=1.4, label="CPU Tctl")
    ax.plot(w78["t_rel"], w78["gpu_edge_c"], color="#DD8452", lw=1.4, label="GPU edge")
    ax.plot(w78["t_rel"], w78["board_t3_c"], color="0.55", lw=1.0, ls="--", label="board sensor t3 (Super I/O)")
    ax.axhline(75, color="#C44E52", lw=1, ls=":", label="watchdog abort threshold in this test (75 °C)")
    ax.set_ylim(25, 88)
    stage_marks(ax, marks78, 80)
    ax.set_xlabel("time from stage A start (s)")
    ax.set_ylabel("temperature (°C)")
    ax.set_title("Staged worst case, CPU all-core + FurMark: temperatures")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ax.grid(alpha=0.25)
    out.append(finish(fig, ax, "F12b_furmark_combo_temps.png",
        "What it shows: temperatures during the 600 s staged test (S78). A: stress-ng all-core with --verify alone "
        "(CPU 3500/-25). B: + FurMark with the GPU capped at 1850 MHz / 850 mV flat. C: FurMark with the GPU at "
        "2000 MHz / 900 mV flat. Dashed line: the moment the firmware cut the CPU clock. Read it as: the peak stays "
        "under 70 °C, and Tctl turns down after the CPU clamp. n = 1 run.",
        files[1:], len(w78), me, filt="1 Hz collector samples"))

    # (c) SoC power, all three runs
    fig, ax = single((9, 4.8))
    for j, (_, w, _) in enumerate(s76):
        ax.plot(w["t_rel"], w["gpu_power_sw_w"], color=col76[j], lw=1.2, label=lab76[j])
    ax.plot(w78["t_rel"], w78["gpu_power_sw_w"], color="#8172B3", lw=1.2,
            label="S78 staged CPU all-core + FurMark (stages A, B, C)")
    stage_marks(ax, marks78, 30)
    ax.set_xlabel("time from start of the run (s); S78 stage marks shown")
    ax.set_ylabel("SoC package power PPT (W, software, not validated)")
    ax.set_title("FurMark worst cases: SoC package power")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.25)
    out.append(finish(fig, ax, "F12c_furmark_power.png",
        "What it shows: SMU-reported SoC package power (CPU + GPU + uncore; software reading, no wall meter) for the "
        "three FurMark runs on a common time axis. Read it as: FurMark alone draws ~127 W on Stock-community and ~155 W on the Graphics point; with the CPU all-core load "
        "the SoC reaches 176-183 W in stage C, and about 86 s later the firmware clamp drops it to 152-162 W "
        "(dashed line). n = 1 run each.",
        files, files_n, me, filt="1 Hz collector samples"))

    # (d) S78 CPU clock: the firmware clamp
    fig, ax = single((9, 4.5))
    ax.plot(w78["t_rel"], w78["cpu_mhz_mean"], color="#55A868", lw=1.4, label="CPU effective clock, mean of 16 CPUs")
    stage_marks(ax, marks78, 3700)
    ax.set_ylim(0, 4000)
    ax.set_xlabel("time from stage A start (s)")
    ax.set_ylabel("CPU effective clock (MHz)")
    ax.set_title("Staged worst case: CPU clock and the firmware clamp")
    ax.grid(alpha=0.25)
    out.append(finish(fig, ax, "F12d_furmark_combo_cpu_clock.png",
        "What it shows: the mean effective clock of all 16 CPUs during S78 (stress-ng all-core keeps running the "
        "whole time). Read it as: the CPU holds ~3.5 GHz through stages A and B and the start of C; with FurMark at "
        "2000 MHz the firmware then cuts the CPU to ~570 MHz and keeps it there to the end, while stress-ng keeps "
        "verifying. The trigger (time-averaged power limit or a PROCHOT-type signal) is not identified. n = 1 run.",
        files[1:], len(w78), me, filt="1 Hz collector samples"))

    # (e) GPU clock, all three runs
    fig, ax = single((9, 4.5))
    for j, (_, w, _) in enumerate(s76):
        ax.plot(w["t_rel"], w["gpu_sclk_mhz"], color=col76[j], lw=1.2, label=lab76[j])
    ax.plot(w78["t_rel"], w78["gpu_sclk_mhz"], color="#8172B3", lw=1.2,
            label="S78 staged CPU all-core + FurMark (stages A, B, C)")
    stage_marks(ax, marks78, 2150)
    ax.set_ylim(0, 2300)
    ax.set_xlabel("time from start of the run (s); S78 stage marks shown")
    ax.set_ylabel("GPU clock (MHz)")
    ax.set_title("FurMark worst cases: GPU clock")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.25)
    out.append(finish(fig, ax, "F12e_furmark_gpu_clock.png",
        "What it shows: the GPU clock reported during the three FurMark runs. Read it as: the GPU holds its cap "
        "(1850 MHz on Stock-community and in stage B, 2000 MHz on the Graphics point and in stage C); the firmware "
        "clamp in S78 cut the CPU, not the GPU. n = 1 run each.",
        files, files_n, me, filt="1 Hz collector samples"))
    print("\n".join(out))

if __name__ == "__main__":
    main()
