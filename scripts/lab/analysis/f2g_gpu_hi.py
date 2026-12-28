#!/usr/bin/env python3
"""GPU above 2000 MHz (S57, gpu_vf_hi.py): extended V-f curve, throughput and temperature at 40 CU.

Usage: f2g_gpu_hi.py [S57=S57-F2g-gpuhi] [S42=S42-F3-gpu8g] [S13=S13-F2b-vf40]
Outputs: data/processed/F2g_gpu_hi_steps.csv, plots/F2g_gpu_hi.png
Panels (2 x 2):
  A  requested VDDGFX vs SCLK: 1000-2000 MHz minimum / final curve from the S13 40-CU sweep (2000 MHz from S14) (6c, 512 MiB VRAM
     platform, pp_od path) and every S57 step at 2100 / 2200 MHz (8c, 8 GB, SMU path through a transient governor
     instance, flat curve): pass, memtest failure, watchdog thermal abort (GPU edge 80 C);
  B  vkpeak fp32 scalar / vec4 (TFLOPS) vs SCLK: 2000 MHz = S42 2000@900 arm (n = 10, same 8c/8 GB platform),
     2100 / 2200 = every passing S57 step (one vkpeak run per step; throughput does not depend on the voltage
     while stable, so steps are pooled, n = number of passing steps);
  C  llama-bench pp512 and tg128 indexed to the S42 2000 MHz median (= 100), same pooling;
  D  GPU edge maximum during each S57 vkpeak / llama run vs requested voltage (1 Hz collector), with the 80 C
     abort line.
No theoretical curve is drawn; the dotted reference in B/C is the measured 2000 MHz value.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW, caller, footer, load_results, load_timeseries, multi, save, save_multi  # noqa: E402

COL = {2000: "0.35", 2100: "#4C72B0", 2200: "#C44E52"}


def main():
    me = caller()
    s57 = sys.argv[1] if len(sys.argv) > 1 else "S57-F2g-gpuhi"
    s42 = sys.argv[2] if len(sys.argv) > 2 else "S42-F3-gpu8g"
    s13 = sys.argv[3] if len(sys.argv) > 3 else "S13-F2b-vf40"
    s14 = "S14-F2b-vf"
    d, p57 = load_results(s57)
    ts, _ = load_timeseries(s57)
    for c in ("t_unix", "gpu_edge_c", "gpu_sclk_mhz", "gpu_vddgfx_mv", "gpu_power_sw_w"):
        ts[c] = pd.to_numeric(ts[c], errors="coerce")
    d = d[d.run_id.str.startswith("F2g40hi-")].copy()
    m = d.run_id.str.extract(r"F2g40hi-(\d+)-(\d+)-(\w+)-(\w+)$")
    d["mhz"], d["mv"], d["tag"], d["b"] = m[0].astype(int), m[1].astype(int), m[2], m[3]
    runs = []
    for rid, g in d.groupby("run_id"):
        r = g.iloc[0]
        w = ts[(ts.t_unix >= float(r.t_start)) & (ts.t_unix <= float(r.t_end) + 1)]
        row = {"run_id": rid, "mhz": r.mhz, "mv": r.mv, "tag": r.tag, "bench": r.b,
               "valid": bool(g.valido.astype(str).str.lower().eq("true").all()), "note": str(r.note),
               "edge_max": w.gpu_edge_c.max(), "sclk_med": w.gpu_sclk_mhz.median(),
               "vdd_med": w.gpu_vddgfx_mv.median(), "ppt_med": w.gpu_power_sw_w.median()}
        for _, x in g.iterrows():
            try:
                row[x.metrica] = float(x.valore)
            except ValueError:
                pass
        runs.append(row)
    R = pd.DataFrame(runs).sort_values(["mhz", "mv", "tag", "bench"], ascending=[True, False, True, True])
    os.makedirs(PROC, exist_ok=True)
    R.to_csv(os.path.join(PROC, "F2g_gpu_hi_steps.csv"), index=False)

    # step outcome per (mhz, mv, tag)
    st = []
    for (f, v, t), g in R.groupby(["mhz", "mv", "tag"]):
        thermal = g.note.str.contains("over_temperature").any()
        memfail = g.note.str.contains("memtest error").any()
        st.append({"mhz": f, "mv": v, "tag": t, "pass": bool(g.valid.all()) and not thermal and not memfail,
                   "thermal": thermal, "memfail": memfail})
    ST = pd.DataFrame(st)

    # S42 2000 MHz reference (n = 10)
    d42, p42 = load_results(s42)
    a42 = d42[d42.run_id.str.startswith("F3-g2000_40-") & d42.valido.astype(str).str.lower().eq("true")]
    ref = {k: pd.to_numeric(a42[a42.metrica == k].valore).median() for k in
           ("vkpeak_fp32_scalar_G", "vkpeak_fp32_vec4_G", "llama_pp512_tok_s", "llama_tg128_tok_s")}
    nref = {k: int((a42.metrica == k).sum()) for k in ref}
    # S13 40-CU curve (1000-2000)
    # S13 (40 CU) has 1000-1850; 2000 MHz comes from S14 (same final at 24/40 CU per S13/S14, gpu_state.py)
    cur = {}
    for sx in (s14, s13):
        for f, x in json.load(open(os.path.join(RAW, sx, "gpu_vf_summary.json"))).items():
            if isinstance(x, dict) and x.get("final_mv"):
                cur[int(f)] = (x["min_stable_mv"], x["final_mv"], sx)
    c13 = sorted((f, v[0], v[1]) for f, v in cur.items() if f <= 2000)

    figs, ax = multi((2, 2), (7.5, 5))
    A, B, C, D = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    # A
    f13 = [c[0] for c in c13]
    A.plot(f13, [c[2] for c in c13], "-", color="0.35", lw=1.6, label="final curve 1000–2000 (S13/S14, 6c/512 MiB)")
    A.plot(f13, [c[1] for c in c13], "--", color="0.35", lw=1, label="minimum stable 1000–2000 (S13/S14)")
    for f in (2100, 2200):
        s = ST[(ST.mhz == f) & (ST.tag != "soak")]
        A.scatter(s[s["pass"]].mhz, s[s["pass"]].mv, s=36, color=COL[f], zorder=3,
                  label=f"{f} MHz step passed (S57, 8c/8 GB)")
        A.scatter(s[s.memfail].mhz, s[s.memfail].mv, s=60, marker="x", color=COL[f], lw=1.8, zorder=3,
                  label=f"{f} MHz memtest failure")
        A.scatter(s[s.thermal].mhz, s[s.thermal].mv, s=55, marker="^", color=COL[f], zorder=3,
                  label=f"{f} MHz watchdog thermal abort (80 °C)" if s.thermal.any() else None)
    fin = {f: int(ST[(ST.mhz == f) & ST["pass"]].mv.min()) + 25 for f in (2100, 2200)}
    A.plot([2000, 2100, 2200], [c13[-1][2], fin[2100], fin[2200]], "-", color="#DD8452", lw=1.8,
           label="final curve above 2000 (min + 25 mV, 15-min soak passed)")
    A.axhline(1085, color="#C44E52", ls=":", lw=0.9)
    A.text(1690, 1072, "policy limit 1085 mV", fontsize=7, color="#C44E52")
    A.axvline(2000, color="0.6", ls=":", lw=0.8)
    A.text(2005, 715, "amdgpu OD limit\n(SCLK_MAX 2000)", fontsize=7, color="0.4")
    A.set_xlabel("SCLK (MHz)")
    A.set_ylabel("requested VDDGFX (mV)")
    A.set_title("A — minimum stable voltage, 40 CU (each step n = 1)", fontsize=9)
    A.legend(fontsize=6.3, frameon=False, loc="upper left")
    # B
    ok = R[(R.bench == "vkpeak") & R.valid]
    for k, lab, mk in (("vkpeak_fp32_scalar_G", "fp32 scalar", "o"), ("vkpeak_fp32_vec4_G", "fp32 vec4", "s")):
        xs = [2000, 2100, 2200]
        ys = [ref[k] / 1000] + [ok[ok.mhz == f][k].median() / 1000 for f in (2100, 2200)]
        ns = [nref[k]] + [int((ok.mhz == f).sum()) for f in (2100, 2200)]
        B.plot(xs, ys, marker=mk, color="0.25" if mk == "o" else "#4C72B0", lw=1.4, label=lab)
        for x, y, n in zip(xs, ys, ns):
            B.annotate(f"{y:.2f}\n(n={n})", (x, y), textcoords="offset points", xytext=(6, -14), fontsize=6.5)
    B.set_xlabel("SCLK (MHz)")
    B.set_ylabel("vkpeak (TFLOPS)")
    B.set_title("B — compute throughput, 40 CU (2000 = S42 n = 10; 2100/2200 = passing S57 steps)", fontsize=9)
    B.legend(fontsize=7, frameon=False)
    # C
    okl = R[(R.bench == "llama") & R.valid]
    for k, lab, colr in (("llama_pp512_tok_s", "pp512 (prompt, compute-bound)", "#4C72B0"),
                         ("llama_tg128_tok_s", "tg128 (generation, memory-bound)", "#55A868")):
        ys = [100.0] + [okl[okl.mhz == f][k].median() / ref[k] * 100 for f in (2100, 2200)]
        C.plot([2000, 2100, 2200], ys, marker="o", color=colr, lw=1.4, label=lab)
        for x, y in zip([2100, 2200], ys[1:]):
            C.annotate(f"{y - 100:+.1f} %", (x, y), textcoords="offset points", xytext=(6, -3), fontsize=7)
    C.axhline(100, color="0.6", ls=":", lw=0.8)
    C.set_xlabel("SCLK (MHz)")
    C.set_ylabel("llama-bench, % of 2000 MHz median (S42)")
    C.set_title(f"C — Llama 2 7B Q4_0 (2000 MHz: pp512 {ref['llama_pp512_tok_s']:.0f}, "
                f"tg128 {ref['llama_tg128_tok_s']:.1f} tok/s)", fontsize=9)
    C.legend(fontsize=7, frameon=False)
    # D
    for f in (2100, 2200):
        for b, mk in (("vkpeak", "o"), ("llama", "^")):
            g = R[(R.mhz == f) & (R.bench == b) & (R.tag != "soak")]
            D.scatter(g.mv + (-2 if f == 2100 else 2), g.edge_max, marker=mk, s=34, color=COL[f],
                      label=f"{f} MHz {b}")   # +-2 mV offset so coincident points stay visible
    D.axhline(80, color="#C44E52", lw=0.9)
    D.text(D.get_xlim()[0], 80.4, "watchdog abort 80 °C", fontsize=7, color="#C44E52")
    D.set_xlabel("requested VDDGFX (mV)")
    D.set_ylabel("GPU edge max in run (°C, 1 Hz)")
    D.set_title("D — temperature cost: GPU edge maximum per run", fontsize=9)
    D.legend(fontsize=6.5, frameon=False, loc="lower right")
    for a in ax.flat:
        a.grid(color="0.92", lw=0.6)
    print(R[["run_id", "valid", "edge_max", "sclk_med", "vdd_med", "ppt_med"]].to_string(index=False))
    print("ref", ref, nref, "final", fin)
    for a in ax.flat:
        a.set_title(a.get_title()[4:] if a.get_title()[1:4] == " — " else a.get_title(), fontsize=9)
    print("\n".join(save_multi(figs, ax, ["F2g_gpu_hi_vf.png", "F2g_gpu_hi_vkpeak.png", "F2g_gpu_hi_llama.png",
                                          "F2g_gpu_hi_edge_temp.png"], [p57, p42], len(R), me,
                               filt="each S57 step = one memtest 120 s + one vkpeak + one llama (2 reps); passing "
                                    "steps pooled; thermal abort = watchdog, not instability",
                               context="GPU above the 2000 MHz driver limit (S57): SMU path, flat curve, 40 CU, 8c/16t")))


if __name__ == "__main__":
    main()
