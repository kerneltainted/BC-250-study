#!/usr/bin/env python3
"""GPU frequency x CU atlas from the V-f sweeps (S10-S14): plots P3-P7.

Usage: f2b_vf_map.py
Outputs: data/processed/F2b_vf_steps.csv (one row per tested step), data/processed/F2b_vf_cells.csv,
         plots/P3_gpu_cu_scaling.png, P4_gpu_freq_cu_map.png, P5_gpu_power_sw_map.png,
         P6_gpu_efficiency_sw_map.png, P7_gpu_vf_curve.png
Design limits (declared on the figures):
  - each tested (CU, MHz, mV) step ran once (n=1); throughput is pooled over the stable voltage steps of a
    frequency (performance does not depend on voltage when stable), so n per cell = number of steps;
  - 32 CU never measured (only 24 and 40);
  - power is the SOFTWARE SoC package PPT (hwmon power1_input, whole SoC, not validated, no wall meter): P5/P6 are indicative only,
    taken at the final (validated) voltage of each frequency;
  - S10 steps at 700 mV read back 693 mV, below the 700 mV policy floor (rule 5): shown, not used for the
    minimum stable voltage.
"""
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, caller, footer, load_results, load_timeseries, multi, save, save_multi  # noqa: E402

SESS = ["S10-F2b-vf", "S11-F2b-vf", "S12-F2b-vf", "S13-F2b-vf40", "S14-F2b-vf"]
PAR_CU = {"gpu_vf": 24, "gpu_vf_24cu": 24, "gpu_vf_40cu": 40}
FREQS = [1000, 1250, 1500, 1750, 1850, 2000]
POLICY_FLOOR = 725
MARGIN = 25
METRICS = [("vkpeak_fp32_vec4_G", "vkpeak fp32 vec4 (GFLOPS)"), ("vkpeak_fp16_vec4_G", "vkpeak fp16 vec4 (GFLOPS)"),
           ("llama_pp512_tok_s", "llama 2 7B Q4_0 pp512 (tok/s)"), ("llama_tg128_tok_s", "llama tg128 (tok/s)")]
CUCOL = {24: "#4C72B0", 40: "#C44E52"}


def load():
    rows, paths, ts_all = [], [], []
    for s in SESS:
        d, p = load_results(s)
        paths.append(p)
        d = d[d.parametro.isin(PAR_CU)].copy()
        m = d.livello.str.extract(r"(\d+)MHz@(\d+)mV")
        d["mhz"], d["mv"] = m[0].astype(float), m[1].astype(float)
        d["cu"] = d.parametro.map(PAR_CU)
        d["session"] = s
        d["phase"] = d.run_id.str.extract(r"-(down|start|soak|up)-")[0].fillna("other")
        rows.append(d)
        ts, _ = load_timeseries(s)
        ts["session"] = s
        for c in ("t_unix", "gpu_power_sw_w", "gpu_vddgfx_mv"):  # repeated header lines after collector restarts
            ts[c] = pd.to_numeric(ts[c], errors="coerce")
        ts_all.append(ts)
    return pd.concat(rows, ignore_index=True), paths, pd.concat(ts_all, ignore_index=True)


def power_for_runs(d, ts):
    """Median software GPU power and VDDGFX readback within each run window (trimmed 2 s / 1 s)."""
    out = {}
    for (s, rid), g in d.groupby(["session", "run_id"]):
        t0, t1 = g.t_start.iloc[0], g.t_end.iloc[0]
        if not (np.isfinite(t0) and np.isfinite(t1)):
            continue
        w = ts[(ts.session == s) & (ts.t_unix >= t0 + 2) & (ts.t_unix <= t1 - 1)]
        if len(w):
            out[(s, rid)] = (w.gpu_power_sw_w.median(), w.gpu_vddgfx_mv.median(), len(w))
    return out


def main():
    me = caller()
    d, paths, ts = load()
    pw = power_for_runs(d, ts)

    # step classification: an invalid run is a STABILITY failure only when memtest_vulkan reported an
    # error; watchdog aborts (thermal, S13 2000 MHz @ 1025 mV overvoltage) and timeouts are other causes.
    note = d.note.astype(str)
    d["fail_kind"] = np.where(d.valido, "", np.where(note.str.contains("memtest error"), "memtest",
                              np.where(note.str.contains("watchdog abort"), "thermal_abort", "other")))
    step = (d.groupby(["cu", "mhz", "mv"])
            .agg(memtest_fail=("fail_kind", lambda x: (x == "memtest").any()),
                 thermal_abort=("fail_kind", lambda x: (x == "thermal_abort").any()),
                 other_invalid=("fail_kind", lambda x: (x == "other").any()),
                 any_valid=("valido", "any"), runs=("run_id", "nunique"),
                 sessions=("session", lambda x: ",".join(sorted(set(x)))))
            .reset_index())
    step["valid"] = step.any_valid & ~step.memtest_fail & ~step.thermal_abort
    step["below_policy"] = step.mv < POLICY_FLOOR
    step.to_csv(os.path.join(PROC, "F2b_vf_steps.csv"), index=False)

    vf = []
    for cu in (24, 40):
        for f in FREQS:
            st = step[(step.cu == cu) & (step.mhz == f)]
            if not len(st):
                continue
            ok = st[st.valid & ~st.below_policy]
            fail = st[st.memtest_fail]
            vmin = ok.mv.min() if len(ok) else np.nan
            first_fail = fail.mv.max() if len(fail) else np.nan
            vf.append({"cu": cu, "mhz": f, "min_stable_mv": vmin, "first_fail_mv": first_fail,
                       "floor_bound": bool(len(fail) == 0 and vmin == POLICY_FLOOR),
                       "final_mv": vmin + MARGIN if np.isfinite(vmin) else np.nan})
    vf = pd.DataFrame(vf)

    # throughput cells, pooled over stable steps (valid runs only)
    v = d[d.valido & ~d.metrica.str.endswith("_sd")]
    cells = []
    for (cu, f), g in v.groupby(["cu", "mhz"]):
        fin = vf[(vf.cu == cu) & (vf.mhz == f)].final_mv
        fin = float(fin.iloc[0]) if len(fin) else np.nan
        for met, _ in METRICS:
            x = g[g.metrica == met]
            if not len(x):
                continue
            r = {"cu": cu, "mhz": f, "metrica": met, "n": len(x), "median": x.valore.median(),
                 "q1": x.valore.quantile(.25), "q3": x.valore.quantile(.75)}
            xf = x[x.mv == fin]
            pws = [pw[(s, rid)] for s, rid in zip(xf.session, xf.run_id) if (s, rid) in pw]
            if pws:
                r["power_sw_w"] = float(np.median([p[0] for p in pws]))
                r["vddgfx_read_mv"] = float(np.median([p[1] for p in pws]))
                r["final_mv"] = fin
                r["eff_per_w"] = float(np.median(xf.valore)) / r["power_sw_w"]
            cells.append(r)
    cells = pd.DataFrame(cells)
    cells.to_csv(os.path.join(PROC, "F2b_vf_cells.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(vf.to_string(index=False))
        print(cells.round(2).to_string(index=False))
    n_runs = d.run_id.nunique()

    # ---- P3: throughput vs frequency, 24 vs 40 CU
    figs, axs = multi(4, (7.5, 4.8))
    for ax, (met, lab) in zip(axs, METRICS):
        for cu in (24, 40):
            c = cells[(cells.cu == cu) & (cells.metrica == met)].sort_values("mhz")
            ax.errorbar(c.mhz, c["median"], yerr=[c["median"] - c.q1, c.q3 - c["median"]], fmt="o-", ms=4,
                        lw=1.6, capsize=2, color=CUCOL[cu], label=f"{cu} CU")
            for _, r in c.iterrows():
                ax.annotate(f"n={int(r.n)}", (r.mhz, r["median"]), textcoords="offset points", xytext=(0, -11),
                            fontsize=5.5, ha="center", color="0.4")
        a = cells[(cells.metrica == met)].pivot(index="mhz", columns="cu", values="median")
        if 24 in a and 40 in a:
            ratio = (a[40] / a[24]).dropna()
            items = [f"{int(k)}: {r:.2f}" for k, r in ratio.items()]
            ax.text(0.02, 0.97, "40/24 CU ratio\n" + "\n".join(", ".join(items[i:i + 3]) for i in range(0, len(items), 3)),
                    transform=ax.transAxes, fontsize=6, va="top", color="0.3")
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("GPU clock cap SCLK (MHz)")
        ax.set_ylabel(lab)
        ax.grid(color="0.92", lw=0.6)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    save_multi(figs, axs, ["P3a_gpu_cu_scaling_fp32.png", "P3b_gpu_cu_scaling_fp16.png",
                           "P3c_gpu_cu_scaling_pp512.png", "P3d_gpu_cu_scaling_tg128.png"], paths, n_runs, me,
               context="P3 — GPU throughput vs clock, 24 vs 40 CU (median, IQR over stable voltage steps)")

    # ---- P4/P5/P6: freq x CU maps
    def heat(names, title, specs, fmt):
        figs, axs = multi(len(specs), (6, 5))
        axs = np.atleast_1d(axs)
        for ax, (met, col, lab, cmap) in zip(axs, specs):
            p = cells[cells.metrica == met].pivot(index="mhz", columns="cu", values=col).reindex(FREQS)
            nn = cells[cells.metrica == met].pivot(index="mhz", columns="cu", values="n").reindex(FREQS)
            im = ax.imshow(p.values, cmap=cmap, aspect="auto", origin="lower")
            for i in range(p.shape[0]):
                for j in range(p.shape[1]):
                    val = p.values[i, j]
                    if np.isfinite(val):
                        ax.text(j, i, fmt.format(val) + (f"\nn={int(nn.values[i, j])}" if col == "median" else ""),
                                ha="center", va="center", fontsize=7,
                                color="k" if im.norm(val) > 0.55 else "w")  # dark-to-light colormaps
            ax.set_xticks(range(p.shape[1]), [f"{c} CU" for c in p.columns])
            ax.set_yticks(range(len(FREQS)), FREQS)
            ax.set_ylabel("GPU clock cap SCLK (MHz)")
            ax.set_xlabel("active compute units (32 CU not measured)")
            ax.set_title(lab, fontsize=8.5)
            ax.figure.colorbar(im, ax=ax, fraction=0.05).set_label(lab)
        save_multi(figs, axs, names, paths, n_runs, me, context=title)

    heat(["P4a_gpu_map_fp32.png", "P4b_gpu_map_fp16.png", "P4c_gpu_map_pp512.png", "P4d_gpu_map_tg128.png"],
         "P4 — frequency × CU map (median over stable voltage steps)",
         [(m, "median", lab, "viridis") for m, lab in METRICS], "{:.0f}")
    heat(["P5a_gpu_power_map_vkpeak.png", "P5b_gpu_power_map_llama.png"],
         "P5 — software SoC package power at the final voltage (not validated; n=1 per cell)",
         [("vkpeak_fp32_vec4_G", "power_sw_w", "SoC power during vkpeak fp32 (W)", "magma"),
          ("llama_tg128_tok_s", "power_sw_w", "SoC power during llama-bench (W)", "magma")], "{:.0f} W")
    heat(["P6a_gpu_eff_map_fp32.png", "P6b_gpu_eff_map_pp512.png", "P6c_gpu_eff_map_tg128.png"],
         "P6 — efficiency per software watt at the final voltage (indicative; n=1 per cell)",
         [("vkpeak_fp32_vec4_G", "eff_per_w", "fp32 GFLOPS / W", "cividis"),
          ("llama_pp512_tok_s", "eff_per_w", "pp512 tok / J", "cividis"),
          ("llama_tg128_tok_s", "eff_per_w", "tg128 tok / J", "cividis")], "{:.2f}")

    # ---- P7: V-f curve
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for cu, dx in ((24, -12), (40, 12)):
        st = step[step.cu == cu]
        ok = st[st.valid & ~st.below_policy]
        ax.scatter(ok.mhz + dx, ok.mv, s=18, color=CUCOL[cu], alpha=0.35, lw=0, label=f"{cu} CU stable step")
        bp = st[st.below_policy & st.valid]
        ax.scatter(bp.mhz + dx, bp.mv, s=22, facecolors="none", edgecolors=CUCOL[cu], lw=0.8,
                   label=f"{cu} CU stable but < policy floor (693 mV read)" if len(bp) else None)
        fl = st[st.memtest_fail]
        ax.scatter(fl.mhz + dx, fl.mv, s=40, marker="x", color=CUCOL[cu], lw=1.4,
                   label=f"{cu} CU failure (memtest error)")
        ta = st[st.thermal_abort]
        ax.scatter(ta.mhz + dx, ta.mv, s=40, marker="^", color=CUCOL[cu], lw=0,
                   label=f"{cu} CU thermal abort (overvoltage, not instability)" if len(ta) else None)
        c = vf[vf.cu == cu].sort_values("mhz")
        ax.plot(c.mhz + dx, c.final_mv, "-", lw=1.8, color=CUCOL[cu], label=f"{cu} CU final (min + {MARGIN} mV)")
        ax.plot(c.mhz + dx, c.min_stable_mv, "--", lw=1, color=CUCOL[cu])
    ax.axhline(POLICY_FLOOR, color="0.6", lw=0.8, ls=":")
    ax.text(FREQS[0] - 40, POLICY_FLOOR + 3, "policy floor 725 mV requested", fontsize=7, color="0.4")
    ax.set_xlabel("SCLK (MHz)")
    ax.set_ylabel("requested VDDGFX (mV; readback ~7–19 mV lower)")
    ax.set_title("P7 — minimum stable voltage (dashed) and final curve, 24 vs 40 CU\n"
                 "stability = vkpeak + llama-bench + memtest_vulkan without errors; each step n=1", fontsize=9)
    ax.grid(color="0.92", lw=0.6)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    footer(fig, paths, n_runs, me)
    save(fig, "P7_gpu_vf_curve.png")


if __name__ == "__main__":
    main()
