#!/usr/bin/env python3
"""GPU frequency sweep (F7): performance, software power and efficiency per validated point, 1250-2200 MHz.

Usage: f7_gpusweep.py [SESSION=S63-F7-gpusweep]
Each point = capped governor instance at its own validated voltage, flat curve, 40 CU, CPU stock 8c, 8 GB.
n = 5 per point and bench (vkpeak; llama-bench), random order. Per run: in-run median SoC PPT (collector, 1 Hz;
vkpeak window t_start + 2 .. t_end - 1; llama per phase, pp512 and tg128 timed from the llama-bench JSON as in
llama_phase_power.py, review 11/11 I7) and pre-run idle PPT (t_start - 15 .. t_start - 3). Power is the SMU-reported
SoC package PPT (software, not validated, includes the idle CPU and the rest of the SoC). Efficiency = metric /
in-run PPT (total). No idle subtraction in the figure: with a flat curve the idle VDDGFX equals the cap voltage, so
the idle level itself rises with the cap (review I7); metric / (in-run - idle) is kept in the CSV only. The pp512
phase lasts only ~3-5 s (1-3 samples at 1 Hz, n_pp in the runs CSV): its power is kept in the CSV, not plotted.
Per-run gate: in-run median sclk >= cap - 15 MHz (runs failing it are excluded and counted).
Outputs: data/processed/F7_gpusweep_points.csv, F7_gpusweep_runs.csv, plots/F7_gpusweep.png
"""
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW, boot_ci, caller, footer, load_results, load_timeseries, multi, save, save_multi  # noqa: E402
from llama_phase_power import entries, ts_of  # noqa: E402

MET = {"vkpeak": "vkpeak_fp32_vec4_G", "llama_pp": "llama_pp512_tok_s", "llama_tg": "llama_tg128_tok_s"}


def main():
    me = caller()
    s = sys.argv[1] if len(sys.argv) > 1 else "S63-F7-gpusweep"
    df, path = load_results(s)
    ts, _ = load_timeseries(s)
    for c in ("t_unix", "gpu_power_sw_w", "gpu_sclk_mhz", "gpu_vddgfx_mv", "gpu_edge_c"):
        ts[c] = pd.to_numeric(ts[c], errors="coerce")
    df = df[df.parametro == "gpu_sweep"].copy()
    m = df.livello.str.extract(r"(\d+)MHz@(\d+)mV")
    df["mhz"], df["mv"] = m[0].astype(int), m[1].astype(int)
    runs = []
    for rid, g in df.groupby("run_id"):
        r = g.iloc[0]
        t0, t1 = float(r.t_start), float(r.t_end)
        w = ts[(ts.t_unix >= t0 + 2) & (ts.t_unix <= t1 - 1)]
        pre = ts[(ts.t_unix >= t0 - 15) & (ts.t_unix <= t0 - 3)]
        row = {"run_id": rid, "bench": r.bench, "mhz": r.mhz, "mv": r.mv,
               "valid": bool(g.valido.astype(str).str.lower().eq("true").all()),
               "sclk_med": w.gpu_sclk_mhz.median(), "vdd_med": w.gpu_vddgfx_mv.median(),
               "edge_max": w.gpu_edge_c.max(), "ppt_run": w.gpu_power_sw_w.median(),
               "ppt_idle": pre.gpu_power_sw_w.median() if len(pre) >= 5 else np.nan, "n_s": len(w)}
        for _, x in g.iterrows():
            if x.metrica in MET.values():
                row[x.metrica] = float(x.valore)
        row["ppt_pp"] = row["ppt_tg"] = row["n_pp"] = np.nan
        art = os.path.join(RAW, s, "runs", f"{rid}.art")
        if r.bench == "llama" and os.path.exists(art):
            try:
                es = entries(art)
                pp = next(e for e in es if e.get("n_prompt") == 512 and e.get("n_gen") == 0)
                tg = next(e for e in es if e.get("n_gen") == 128 and e.get("n_prompt") == 0)
                t_pp, t_tg = ts_of(pp), ts_of(tg)
                t_tg_end = min(t1, t_tg + 2 + sum(tg["samples_ns"]) / 1e9)
                wpp = ts[(ts.t_unix >= t_pp + 1) & (ts.t_unix < t_tg - 1)]
                row["ppt_pp"], row["n_pp"] = wpp.gpu_power_sw_w.median(), len(wpp)
                row["ppt_tg"] = ts[(ts.t_unix >= t_tg + 1) & (ts.t_unix <= t_tg_end - 1)].gpu_power_sw_w.median()
            except (StopIteration, ValueError, KeyError):
                pass
        row["gate"] = bool(row["valid"] and len(w) >= 3 and row["sclk_med"] >= r.mhz - 15)
        runs.append(row)
    R = pd.DataFrame(runs)
    os.makedirs(PROC, exist_ok=True)
    R.to_csv(os.path.join(PROC, "F7_gpusweep_runs.csv"), index=False)
    print("gate failures:", R[~R.gate].groupby(["mhz", "bench"]).size().to_dict())
    G = R[R.gate]
    pts = []
    for f, g in G.groupby("mhz"):
        p = {"mhz": f, "mv": int(g.mv.iloc[0])}
        for k, met in MET.items():
            b = "vkpeak" if k == "vkpeak" else "llama"
            gb = g[g.bench == b]
            x = gb[met].dropna().to_numpy() if met in gb else np.array([])
            if len(x) == 0:
                continue
            p[f"{k}_med"] = np.median(x)
            p[f"{k}_n"] = len(x)
            p[f"{k}_lo"], p[f"{k}_hi"] = boot_ci(x) if len(x) >= 3 else (np.nan, np.nan)
            ppt = gb.ppt_run.median() if k == "vkpeak" else gb[f"ppt_{k[-2:]}"].median()
            idle = gb.ppt_idle.median()
            p[f"{k}_ppt"], p[f"{k}_idle"] = ppt, idle
            p[f"{k}_per_w"] = p[f"{k}_med"] / ppt
            p[f"{k}_per_w_over_idle"] = p[f"{k}_med"] / (ppt - idle) if ppt > idle else np.nan
        p["edge_max"] = g.edge_max.max()
        pts.append(p)
    P = pd.DataFrame(pts).sort_values("mhz")
    P.to_csv(os.path.join(PROC, "F7_gpusweep_points.csv"), index=False)
    with pd.option_context("display.width", 240):
        print(P.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    figs, ax = multi(5, (7.5, 4.8))
    A, B, B2, C, D = ax
    x = P.mhz
    A.errorbar(x, P.vkpeak_med / 1000, yerr=[(P.vkpeak_med - P.vkpeak_lo) / 1000, (P.vkpeak_hi - P.vkpeak_med) / 1000],
               marker="o", color="0.25", capsize=2, lw=1.4, label="vkpeak fp32 vec4 (TFLOPS)")
    A.set_ylabel("vkpeak fp32 vec4 (TFLOPS)")
    A.set_title("A — compute throughput (median, bootstrap 95 % CI, n = 5)", fontsize=9)
    B.errorbar(x, P.llama_pp_med, yerr=[P.llama_pp_med - P.llama_pp_lo, P.llama_pp_hi - P.llama_pp_med], marker="o",
               color="#4C72B0", capsize=2, lw=1.4, label="pp512 (tok/s)")
    B.set_ylabel("llama pp512 (tok/s)")
    B2.errorbar(x, P.llama_tg_med, yerr=[P.llama_tg_med - P.llama_tg_lo, P.llama_tg_hi - P.llama_tg_med], marker="o",
                color="#55A868", capsize=2, lw=1.4, label="tg128 (tok/s)")
    B2.set_ylabel("llama tg128 (tok/s)")
    B2.set_title("Llama 2 7B Q4_0 token generation tg128 (median, bootstrap 95 % CI)", fontsize=9)
    B.set_title("Llama 2 7B Q4_0 prompt processing pp512 (median, bootstrap 95 % CI)", fontsize=9)
    for k, lab, col in (("vkpeak", "vkpeak", "0.25"), ("llama_tg", "llama tg128 phase", "#55A868")):
        C.plot(x, P[f"{k}_ppt"], marker="o", color=col, lw=1.4, label=f"in-run, {lab}")
    C.plot(x, P["vkpeak_idle"], ls="--", color="0.5", lw=0.9, label="pre-run idle (1000 MHz at the cap voltage)")
    C.set_ylabel("SoC package PPT (W, software, not validated)")
    C.set_title("C — power (median of runs; idle rises with the flat-curve voltage)", fontsize=9)
    C.legend(fontsize=6.8, frameon=False)
    for k, lab, col, unit in (("vkpeak", "vkpeak fp32", "0.25", "GFLOPS/W"), ("llama_tg", "tg128", "#55A868", "tok/s/W")):
        e = P[f"{k}_per_w"].to_numpy()
        i_max = int(np.nanargmax(e))
        D.plot(x, 100 * e / e[i_max], marker="o", color=col, lw=1.4,
               label=f"{lab} (max {e[i_max]:.3g} {unit} at {P.mhz.iloc[i_max]} MHz)")
    D.set_ylabel("efficiency, % of its own maximum (metric / total SoC PPT)")
    D.set_title("D — efficiency per workload (absolute values in the CSV)", fontsize=9)
    D.legend(fontsize=6.8, frameon=False)
    for a in ax.flat:
        a.set_xlabel("GPU SCLK cap (MHz), each at its own screened voltage, flat curve")
        a.grid(color="0.92", lw=0.6)
        if a.get_title()[1:4] == " — ":
            a.set_title(a.get_title()[4:], fontsize=9)
    print("\n".join(save_multi(figs, ax, ["F7_gpusweep_vkpeak.png", "F7_gpusweep_pp512.png", "F7_gpusweep_tg128.png",
                                          "F7_gpusweep_power.png", "F7_gpusweep_efficiency.png"], [path],
                               int(G.run_id.nunique()), me, filt="valid runs passing the clock gate; n per point in the CSV",
                               context=f"GPU frequency sweep, 40 CU, CPU stock 8c, 8 GB ({s})")))


if __name__ == "__main__":
    main()
