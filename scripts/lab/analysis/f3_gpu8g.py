#!/usr/bin/env python3
"""Phase 3 — GPU on the 8c/16t + 8 GB VRAM platform (S42): community governor vs governor-capped validated points.

Usage: f3_gpu8g.py [SESSION=S42-F3-gpu8g]
Arms (plans/specs/F3-gpu8g.json): base = community governor (default curve 1000-1850 MHz, 24 CU); g1500_40 /
g1850_40 / g2000_40 = separate governor instance capped at F with the validated S09-S14 curve, 40 CU.
Within-session effects vs base: ratio of medians, bootstrap 95 % CI, MWU, Holm per arm over the primary metrics.
Clock check: median gpu_sclk_mhz / gpu_vddgfx_mv from the 1 Hz collector inside each run window (t_start..t_end),
plus max gpu_edge_c and median software GPU power (not validated).
Cross-session reference only (different platform: 6c, VRAM 512 MiB): S02 community, S03 factory (same tools).
Outputs: data/processed/F3_gpu8g_table.csv, F3_gpu8g_clocks.csv, plots/F3_gpu8g_effects.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PRIMARY, PROC, adjust, caller, compare_two, effects_figure, footer, load_results,  # noqa: E402
                    load_timeseries, save, summarize)

METRICS = [("vkpeak", "vkpeak_fp32_vec4_G"), ("vkpeak", "vkpeak_fp16_vec4_G"), ("vkpeak", "vkpeak_int32_vec4_G"),
           ("vkpeak", "vkpeak_fp64_scalar_G"), ("llama", "llama_pp512_tok_s"), ("llama", "llama_tg128_tok_s")]
ARMS = [("g1500_40", "1500@750 mV cap, 40 CU", "#2a7fb8"), ("g1850_40", "1850@850 mV cap, 40 CU", "#e08a1e"),
        ("g2000_40", "2000@900 mV cap, 40 CU", "#7a3fa0")]
CAP = {"base": 1850, "g1500_40": 1500, "g1850_40": 1850, "g2000_40": 2000}
CUS = {"base": 24, "g1500_40": 40, "g1850_40": 40, "g2000_40": 40}
REF = {"S02-F1c": "community 6c/512MiB (S02)", "S03-F1f": "factory 6c/512MiB (S03)"}


# Holm family declared per arm (review 10/11 I3): vkpeak fp32/fp16 included with the PRIMARY throughput metrics
FAMILY = PRIMARY + ["vkpeak_fp32_vec4_G", "vkpeak_fp16_vec4_G"]


def main():
    me = caller()
    s = sys.argv[1] if len(sys.argv) > 1 else "S42-F3-gpu8g"
    df, path = load_results(s)
    ts, tpath = load_timeseries(s)
    v = df[df.valido & (df.parametro != "control")].copy()
    v["cond"] = v.run_id.str.extract(r"^F3-([a-z0-9_]+)-")[0]
    rows = []
    for cond in ["base"] + [a for a, _, _ in ARMS]:
        for par, met in METRICS:
            x = v[(v.cond == cond) & (v.parametro == par) & (v.metrica == met)].valore.to_numpy(float)
            r = {"session": s, "cond": cond, "parametro": par, "metrica": met, **summarize(x)}
            if cond != "base":
                ref = v[(v.cond == "base") & (v.parametro == par) & (v.metrica == met)].valore.to_numpy(float)
                r.update(compare_two(ref, x))
            rows.append(r)
    for rs, lab in REF.items():
        d, _ = load_results(rs)
        d = d[d.valido]
        for par, met in METRICS:
            x = d[d.metrica == met].valore.to_numpy(float)
            if len(x):
                rows.append({"session": rs, "cond": lab, "parametro": par, "metrica": met, **summarize(x)})
    tab = pd.DataFrame(rows)
    tab = adjust(tab[tab.session == s], primary=FAMILY).pipe(lambda t: pd.concat([t, tab[tab.session != s]], ignore_index=True))
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F3_gpu8g_table.csv"), index=False)

    # clock / voltage / temperature reached inside each run window
    runs = df[df.valido].groupby("run_id").agg(t0=("t_start", "first"), t1=("t_end", "first"),
                                               parametro=("parametro", "first")).reset_index()
    runs["cond"] = runs.run_id.str.extract(r"^F3-([a-z0-9_]+)-")[0].replace({"ctrl": "base"})
    crow = []
    for _, r in runs.iterrows():
        w = ts[(ts.t_unix >= float(r.t0)) & (ts.t_unix <= float(r.t1))]
        if len(w) < 3:
            continue
        cap = CAP.get(r.cond, 1850)
        pre = ts[(ts.t_unix >= float(r.t0) - 15) & (ts.t_unix <= float(r.t0) - 3)]
        busy = w[w.gpu_sclk_mhz >= cap - 25]           # at the cap (review I2: >= 900 was true by construction)
        crow.append({"run_id": r.run_id, "cond": r.cond, "parametro": r.parametro, "n_s": len(w),
                     "busy_frac": len(busy) / len(w),
                     "sclk_med": busy.gpu_sclk_mhz.median(), "sclk_max": w.gpu_sclk_mhz.max(),
                     "vdd_med": busy.gpu_vddgfx_mv.median(), "vdd_max": w.gpu_vddgfx_mv.max(),
                     "edge_max": w.gpu_edge_c.max(), "pw_med": busy.gpu_power_sw_w.median(),
                     "pw_idle": pre.gpu_power_sw_w.median()})
    clk = pd.DataFrame(crow)
    # independent per-run check of CU count x clock: vkpeak fp32 vec4 per CU*MHz (128 FLOP/CU/clk peak = 0.128)
    fp = v[v.metrica == "vkpeak_fp32_vec4_G"].set_index("run_id").valore
    clk["fp32_per_cu_mhz"] = [fp.get(r.run_id, np.nan) / (CUS.get(r.cond, np.nan) * CAP.get(r.cond, np.nan))
                              for r in clk.itertuples()]
    clk.to_csv(os.path.join(PROC, "F3_gpu8g_clocks.csv"), index=False)
    agg = clk.groupby(["cond", "parametro"]).agg(n=("run_id", "count"), busy=("busy_frac", "median"),
                                                 sclk=("sclk_med", "median"), sclk_max=("sclk_max", "max"),
                                                 vdd=("vdd_med", "median"), vdd_max=("vdd_max", "max"),
                                                 edge_max=("edge_max", "max"), pw=("pw_med", "median"), pw_idle=("pw_idle", "median"),
                                                 fp32_cu_mhz=("fp32_per_cu_mhz", "median"))
    pd.set_option("display.width", 200)
    print(agg.round(2).to_string())
    print()
    cols = ["session", "cond", "metrica", "n", "median", "ci_lo", "ci_hi", "delta_pct", "delta_ci_lo",
            "delta_ci_hi", "p_holm"]
    print(tab[cols].to_string(index=False, float_format=lambda f: f"{f:.4g}"))

    t = tab[tab.session == s]
    keys = [(p, m) for p, m in METRICS]
    fig, ntot = effects_figure(t, keys, ARMS, f"{s}: governor-capped points at screened voltages (40 CU) vs community governor "
                         "(24 CU), 8c/16t + 8 GB VRAM", "change vs community governor [%]", primary=FAMILY)
    footer(fig, [path, tpath], ntot, me)
    print(save(fig, "F3_gpu8g_effects.png"))


if __name__ == "__main__":
    main()
