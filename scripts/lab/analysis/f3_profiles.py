#!/usr/bin/env python3
"""Phase 3 — profiles on the 8c/16t + 8 GB platform (S46): Stock-community vs Efficient vs Balanced, n=10.

Usage: f3_profiles.py [SESSION=S46-F3-profiles]
base = CPU stock SMU + community GPU governor (default curve, 24 CU); eff = CPU 3500/-25 + GPU capped 1500@750 mV,
40 CU; bal = CPU 3500/-25 + GPU capped 1850@850 mV, 40 CU (profile.sh). The arms change CPU and GPU settings
together: CPU cells test the CPU undervolt (S45 replication across boots of the profile tool), GPU cells replicate
S42; the session is a cross-session replication plus a software power comparison, not a factorial design.
Per-run gates from the 1 Hz collector (review I3/I5):
  CPU cells (matrixprod all, 7z): gpu_vddnb_mv median (tracks the commanded CPU VID) inside the arm's window
    (base 1100-1175 mV, eff/bal 960-1010 mV) - the CPU point is otherwise verified only at apply;
  GPU cells (vkpeak, llama): sclk median at the cap (base 1850) and vddgfx median <= cap voltage + 10 mV
    (base: community curve, no voltage bound); vkpeak fp32 per CU*MHz as an independent CU x clock check.
Effects vs base: ratio of medians, bootstrap 95 % CI, MWU, Holm per arm over the primary metrics.
Power: SoC package PPT (software, not validated), median of the samples inside the run window, plus the increment
over the same run's pre-run idle PPT (median of t_start-15..t_start-3 s; the idle level depends on the GPU state:
~49 W with the governor stopped, 40.4 W community governor, 38.2 W capped instance) (descriptive). Efficiency = metric / PPT per run (descriptive).
Cross-session reference: S42 arms (same GPU points) and S45 (CPU UV) from data/processed (if present).
Outputs: data/processed/F3_profiles_{table,runs}.csv, plots/F3_profiles_effects.png, plots/F3_profiles_pareto.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (multi, save_multi, PRIMARY, PROC, adjust, caller, compare_two, effects_figure, footer, load_results,  # noqa: E402
                    load_timeseries, save, summarize)

METRICS = [("cpu_mp_all", "cpu_bogo_ops_s"), ("7z_all", "7z_total_mips"), ("vkpeak", "vkpeak_fp32_vec4_G"),
           ("vkpeak", "vkpeak_fp16_vec4_G"), ("llama", "llama_pp512_tok_s"), ("llama", "llama_tg128_tok_s")]
ARMS = [("eff", "Efficient: CPU -25 + GPU 1500@750 cap, 40 CU", "#2a7fb8"),
        ("bal", "Balanced: CPU -25 + GPU 1850@850 cap, 40 CU", "#e08a1e")]
COLS = {"base": "0.35", "eff": "#2a7fb8", "bal": "#e08a1e"}
NAMES = {"base": "Stock-community", "eff": "Efficient", "bal": "Balanced"}
# Holm family declared per arm (review 10/11 I3): the six metrics of METRICS, vkpeak included
FAMILY = PRIMARY + ["vkpeak_fp32_vec4_G", "vkpeak_fp16_vec4_G"]
CAP = {"base": (1850, None), "eff": (1500, 750), "bal": (1850, 850)}
CUS = {"base": 24, "eff": 40, "bal": 40}
VID = {"base": (1100, 1175), "eff": (960, 1010), "bal": (960, 1010)}


PARNAME = {"cpu_mp_all": "stress-ng matrixprod all-core", "7z_all": "7-Zip all threads", "vkpeak": "vkpeak fp32 vec4",
           "llama": "llama-bench (Llama 2 7B Q4_0)"}


def main():
    me = caller()
    s = sys.argv[1] if len(sys.argv) > 1 else "S46-F3-profiles"
    df, path = load_results(s)
    ts, tpath = load_timeseries(s)
    df["cond"] = df.run_id.str.extract(r"^F3-([a-z0-9_]+)-")[0].replace({"ctrl": "base"})
    print(f"valid runs: {df[df.valido].run_id.nunique()}  invalid: {df[~df.valido].run_id.nunique()}")
    for r in df[~df.valido].drop_duplicates("run_id").itertuples():
        print("  invalid:", r.run_id, r.note)

    # per-run collector window + gates
    runs = df[df.valido].drop_duplicates("run_id")
    fp = df[df.valido & (df.metrica == "vkpeak_fp32_vec4_G")].set_index("run_id").valore
    out = []
    for r in runs.itertuples():
        w = ts[(ts.t_unix >= float(r.t_start) + 2) & (ts.t_unix <= float(r.t_end) - 1)]
        if len(w) < 3:                                   # no collector window = gate failure (review 10/11 M3)
            out.append({"run_id": r.run_id, "cond": r.cond, "parametro": r.parametro, "n_s": len(w), "gate_ok": False})
            continue
        pre = ts[(ts.t_unix >= float(r.t_start) - 15) & (ts.t_unix <= float(r.t_start) - 3)]
        cap, vcap = CAP[r.cond]
        at = w[w.gpu_sclk_mhz >= cap - 25]
        row = {"run_id": r.run_id, "cond": r.cond, "parametro": r.parametro, "n_s": len(w),
               "ppt_med_w": w.gpu_power_sw_w.median(),
               "ppt_idle_w": pre.gpu_power_sw_w.median(), "tctl_max_c": w.tctl_c.max(), "edge_max_c": w.gpu_edge_c.max(),
               "vid_med_mv": w.gpu_vddnb_mv.median(), "sclk_med": w.gpu_sclk_mhz.median(),
               "at_cap_frac": len(at) / len(w), "vdd_cap_med": at.gpu_vddgfx_mv.median() if len(at) else np.nan,
               "fp32_per_cu_mhz": fp.get(r.run_id, np.nan) / (CUS[r.cond] * cap)}
        if r.parametro in ("cpu_mp_all", "7z_all"):
            row["gate_ok"] = VID[r.cond][0] <= row["vid_med_mv"] <= VID[r.cond][1]
        elif r.parametro in ("vkpeak", "llama", "control"):
            row["gate_ok"] = bool(row["sclk_med"] >= cap - 25 and
                                  (vcap is None or row["vdd_cap_med"] <= vcap + 10))
        else:
            row["gate_ok"] = True
        out.append(row)
    rr = pd.DataFrame(out)
    os.makedirs(PROC, exist_ok=True)
    rr.to_csv(os.path.join(PROC, "F3_profiles_runs.csv"), index=False)
    bad = rr[~rr.gate_ok.astype(bool)]
    print(f"post-run gate: {len(rr) - len(bad)}/{len(rr)} ok")
    if len(bad):
        print(bad[["run_id", "cond", "parametro", "vid_med_mv", "sclk_med", "vdd_cap_med"]].to_string(index=False))
    gated = set(rr[rr.gate_ok.astype(bool)].run_id)

    v = df[df.valido & df.run_id.isin(gated) & (df.parametro != "control")]
    rows = []
    for cond in ["base"] + [a for a, _, _ in ARMS]:
        for par, met in METRICS:
            x = v[(v.cond == cond) & (v.parametro == par) & (v.metrica == met)].valore.to_numpy(float)
            if not len(x):
                continue
            r = {"session": s, "cond": cond, "parametro": par, "metrica": met, **summarize(x)}
            if cond != "base":
                ref = v[(v.cond == "base") & (v.parametro == par) & (v.metrica == met)].valore.to_numpy(float)
                r.update(compare_two(ref, x))
            rows.append(r)
    tab = adjust(pd.DataFrame(rows), primary=FAMILY)

    # power and efficiency per cell (descriptive)
    prow = []
    for (cond, par), g in rr[rr.run_id.isin(gated) & (rr.parametro != "control")].groupby(["cond", "parametro"]):
        met = dict(METRICS).get(par) if par != "vkpeak" else "vkpeak_fp32_vec4_G"
        perf = v[(v.metrica == met) & v.run_id.isin(g.run_id)].set_index("run_id").valore
        eff = (perf / g.set_index("run_id").ppt_med_w).dropna()
        prow.append({"cond": cond, "parametro": par, "n": len(g), "ppt_w": g.ppt_med_w.median(),
                     "ppt_idle_w": g.ppt_idle_w.median(),
                     "ppt_over_idle_w": (g.ppt_med_w - g.ppt_idle_w).median(), "tctl_max_c": g.tctl_max_c.max(),
                     "edge_max_c": g.edge_max_c.max(), "metric": met, "perf_med": perf.median(),
                     "perf_per_w_med": eff.median(), "vid_med_mv": g.vid_med_mv.median(),
                     "sclk_med": g.sclk_med.median(), "vdd_cap_med": g.vdd_cap_med.median(),
                     "fp32_per_cu_mhz": g.fp32_per_cu_mhz.median()})
    pw = pd.DataFrame(prow)
    pd.concat([tab, pw.assign(session=s, kind="power")], ignore_index=True).to_csv(
        os.path.join(PROC, "F3_profiles_table.csv"), index=False)
    with pd.option_context("display.width", 230, "display.max_rows", 200):
        print(tab.reindex(columns=["cond", "parametro", "metrica", "n", "median", "delta_pct", "delta_ci_lo",
                                   "delta_ci_hi", "p_holm"]).to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        print(pw.round(3).to_string(index=False))

    keys = [(p, m) for p, m in METRICS if len(tab[(tab.parametro == p) & (tab.metrica == m) & (tab.cond != "base")])]
    fig, ntot = effects_figure(tab, keys, ARMS, f"{s}: profiles vs Stock-community (8c/16t + 8 GB), n=10 per cell",
                               "change vs Stock-community [%]", primary=FAMILY)
    footer(fig, [path, tpath], ntot, me)
    print(save(fig, "F3_profiles_effects.png"))

    # performance vs SoC PPT, one panel per workload (descriptive Pareto view)
    pars = [p for p in ("cpu_mp_all", "7z_all", "vkpeak", "llama") if p in set(pw.parametro)]
    figs, axs = multi(len(pars), (7.5, 4.8))
    axs = np.atleast_1d(axs)
    nn = 0
    for ax, par in zip(axs, pars):
        met = "vkpeak_fp32_vec4_G" if par == "vkpeak" else dict(METRICS)[par]
        gb = rr[(rr.cond == "base") & (rr.parametro == par) & rr.run_id.isin(gated)]
        ref = v[(v.metrica == met) & v.run_id.isin(gb.run_id)].valore.median()   # y as % vs Stock-community (M4)
        for cond in ("base", "eff", "bal"):
            g = rr[(rr.cond == cond) & (rr.parametro == par) & rr.run_id.isin(gated)]
            perf = v[(v.metrica == met) & v.run_id.isin(g.run_id)].set_index("run_id").valore
            gg = g.set_index("run_id").join(perf.rename("perf"), how="inner")
            nn += len(gg)
            ax.scatter(gg.ppt_med_w, 100 * (gg.perf / ref - 1), s=16, color=COLS[cond], alpha=.8, lw=0,
                       label=f"{NAMES[cond]} (n={len(gg)})")
        ax.set_xlabel("SoC package PPT, whole-run median (W, software, not validated)", fontsize=8)
        ax.set_ylabel(f"{met.replace('_', ' ')}, % vs Stock-community median", fontsize=8)
        ax.set_title(f"{PARNAME.get(par, par)}: performance vs SoC power per run", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(color="0.92", lw=0.6)
    for ax in axs:
        ax.legend(fontsize=7, frameon=False)
    save_multi(figs, axs, [f"F3_profiles_pareto_{par}.png" for par in pars], [path, tpath], nn, me, filt="valido==true + collector gate", context=f"{s}: performance vs software SoC power per run (not validated)")


if __name__ == "__main__":
    main()
