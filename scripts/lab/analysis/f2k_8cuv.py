#!/usr/bin/env python3
"""Phase 2.5 — CPU undervolt on the 8c/16t platform: stock vs 3500 MHz scale -25, n=10 per cell, interleaved (S45).

Usage: f2k_8cuv.py [SESSION=S45-F2k-8cuvmeas]
Prequalified in S44 (3 validations + mixed soak, VID 993 mV). GPU governor stopped for the whole session (GPU idles
at 2-100 MHz on 8c, see the paper §6/§8). Cells: matrixprod 1t / all (16t), sysbench 8t, 7z all, STREAM 8t
(taskset 4+4 per CCX), soak 900 s x3 per arm (analysed by f2j_cpusoak.py S45-F2k-8cuvmeas F2k_cpusoak_S45).
Effects: ratio of medians vs base, bootstrap 95 % CI, Mann-Whitney, Holm within the arm over the primary metrics.
Post-run gate from the 1 Hz collector (review I5 style): gpu_vddnb_mv tracks the CPU VID (commanded SVI2 code, not
a measured voltage) and cpu_mhz_max the clock; a run whose window falls outside the arm's range is reported.
Software PPT power (SoC package, not validated) and Tctl in the 20 s all-core window are descriptive.
Cross-session reference: S33 (6c) uv25 vs base effects from data/processed/F2j_cpumeas_table.csv (if present).
Outputs: data/processed/F2k_8cuv_table.csv, F2k_8cuv_runs.csv, plots/F2k_8cuv_effects.png
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PROC, adjust, caller, compare_two, effects_figure, footer, load_results,  # noqa: E402
                    load_timeseries, save, summarize)

PRIMARY = {"cpu_mp_1t": "cpu_bogo_ops_s", "cpu_mp_all": "cpu_bogo_ops_s", "sysbench_8t": "sysbench_cpu_events_s",
           "7z_all": "7z_total_mips", "stream_8t": "stream_triad_MBps"}
TARGET_MHZ = 3493                                       # collector APERF/MPERF clock at 3500 MHz
VID_OK = {"base": (1100, 1175), "uv25": (960, 1010)}    # collector gpu_vddnb_mv median inside the run window


def main():
    me = caller()
    s = sys.argv[1] if len(sys.argv) > 1 else "S45-F2k-8cuvmeas"
    df, path = load_results(s)
    ts, tpath = load_timeseries(s)
    df["cond"] = df.livello.astype(str)
    inval = df[~df.valido].drop_duplicates("run_id")
    print(f"valid runs: {df[df.valido].run_id.nunique()}  invalid: {len(inval)}")
    if len(inval):
        print(inval[["run_id", "note"]].to_string(index=False))
    v = df[df.valido & df.parametro.isin(PRIMARY)].copy()

    rows = []
    for par, met in PRIMARY.items():
        g = v[(v.parametro == par) & (v.metrica == met)]
        xb = g[g.cond == "base"].valore.to_numpy(float)
        for c in ("base", "uv25"):
            x = g[g.cond == c].valore.to_numpy(float)
            if len(x):
                r = {"session": s, "parametro": par, "metrica": met, "cond": c, **summarize(x)}
                if c != "base" and len(xb):
                    r.update(compare_two(xb, x))
                rows.append(r)
    tab = adjust(pd.DataFrame(rows))

    # per-run collector window (trim 2 s / 1 s): VID, clock, Tctl, PPT
    runs = df[df.valido & (df.parametro != "control")].drop_duplicates("run_id")
    out = []
    for r in runs.itertuples():
        w = ts[(ts.t_unix >= float(r.t_start) + 2) & (ts.t_unix <= float(r.t_end) - 1)]
        if len(w) < 3:
            continue
        out.append({"run_id": r.run_id, "parametro": r.parametro, "cond": r.cond, "n_s": len(w),
                    "vid_med_mv": w.gpu_vddnb_mv.median(), "cpu_mhz_max": w.cpu_mhz_max.max(),
                    "tctl_max_c": w.tctl_c.max(), "ppt_med_w": w.gpu_power_sw_w.median()})
    rr = pd.DataFrame(out)
    allcore = rr.parametro.isin(["cpu_mp_all", "sysbench_8t", "7z_all", "cpu_mp_all_900s"])
    rr["vid_ok"] = [VID_OK.get(c, (0, 1e9))[0] <= vm <= VID_OK.get(c, (0, 1e9))[1] if a else True
                    for c, vm, a in zip(rr.cond, rr.vid_med_mv, allcore)]
    rr["clk_ok"] = (rr.cpu_mhz_max - TARGET_MHZ).abs() <= 30
    os.makedirs(PROC, exist_ok=True)
    rr.to_csv(os.path.join(PROC, "F2k_8cuv_runs.csv"), index=False)
    bad = rr[~(rr.vid_ok & rr.clk_ok)]
    print(f"post-run collector gate (all-core VID window, clock): {len(rr) - len(bad)}/{len(rr)} ok")
    if len(bad):
        print(bad.to_string(index=False))

    trows = []
    for par in ("cpu_mp_all", "7z_all"):
        for m in ("tctl_max_c", "ppt_med_w", "vid_med_mv"):
            g = rr[rr.parametro == par]
            xb, x = g[g.cond == "base"][m], g[g.cond == "uv25"][m]
            if len(xb) and len(x):
                cmp = compare_two(xb, x)
                trows.append({"session": s, "parametro": par, "metrica": m, "cond": "uv25", **summarize(x),
                              "base_median": xb.median(), "hl_shift": cmp.get("hl_shift"), "p_mwu": cmp.get("p_mwu")})
    ttab = pd.DataFrame(trows)

    ref = os.path.join(PROC, "F2j_cpumeas_table.csv")
    xrows = []
    if os.path.exists(ref):
        r6 = pd.read_csv(ref)
        r6 = r6[(r6.cond == "uv25") & r6.metrica.isin(PRIMARY.values())]
        for _, r in r6.iterrows():
            xrows.append({"session": "S33-F2j-cpumeas (6c)", "parametro": r.parametro, "metrica": r.metrica,
                          "cond": "uv25", "n": r.n, "delta_pct": r.delta_pct, "delta_ci_lo": r.delta_ci_lo,
                          "delta_ci_hi": r.delta_ci_hi})
    full = pd.concat([tab, ttab, pd.DataFrame(xrows)], ignore_index=True)
    full.to_csv(os.path.join(PROC, "F2k_8cuv_table.csv"), index=False)
    with pd.option_context("display.width", 230, "display.max_rows", 200):
        cols = ["session", "parametro", "metrica", "cond", "n", "median", "delta_pct", "delta_ci_lo", "delta_ci_hi",
                "p_holm"]
        print(tab.reindex(columns=cols).to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        print(ttab.reindex(columns=["parametro", "metrica", "n", "base_median", "median", "hl_shift", "p_mwu"])
              .round(3).to_string(index=False))
        if xrows:
            print(pd.DataFrame(xrows).to_string(index=False, float_format=lambda f: f"{f:.3g}"))

    keys = [(p, m) for p, m in PRIMARY.items() if len(tab[(tab.parametro == p) & (tab.cond == "uv25")])]
    fig, ntot = effects_figure(tab, keys, [("uv25", "UV 3500 MHz scale -25 (8c/16t)", "#4C72B0")],
                               f"{s}: CPU undervolt vs stock on 8c/16t, throughput (n=10 per cell)",
                               "% vs stock (median)")
    footer(fig, [path, tpath], ntot, me)
    print(save(fig, "F2k_8cuv_effects.png"))


if __name__ == "__main__":
    main()
