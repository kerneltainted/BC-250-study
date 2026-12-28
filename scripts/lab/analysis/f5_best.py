#!/usr/bin/env python3
"""Final benchmark (2026-11-10) — 'Massimo sostenuto' (best) vs Stock-community 8c (base), in-session,
plus S50 6c factory/community baselines across sessions.

Usage: [F5_PROFILE="3700 -30 2200 975"] f5_best.py [SESSION=S60-F5-best] [S50=S50-F1b-baselines8g]
best = CPU F5_PROFILE (default 3700/-30: 8c OC point, S56; UV fallback 3500/-25) + GPU capped at the F5_PROFILE point
(default 2200@975, S57; earlier 2000@900) 40 CU flat curve,
8 GB VRAM; base = Stock-community 8c (community governor, 24 CU, CPU stock). Run ids F5-base-*/F5-best-*/F5-ctrl-*.
Cells: the 23 S50 cells unchanged + 8c-native extras (matrixprod 16t, sysbench 8/16t, STREAM 6t 3+3 / 8t / 16t, 7z 16,
openssl 16t). n = 10 per cell per arm, random order, control every 6 runs.
Families (declared before the run, make_F5_best.py rule g): Holm over the S50 HEAD metrics (13); BH over the 8c extras
(own family), lat_mem_rd sizes (own family) and every other metric (own family).
Per-run gates (rule c), best arm: GPU benches (vkpeak, llama) need the in-run median sclk >= cap - 15 MHz and median
VDDGFX <= cap mV + 10; CPU benches need the in-run cpu_mhz_max >= CPU_MHZ - 100 (the clock actually reached).
Review 2026-11-11 B2: the PRIMARY result uses every valid run of both arms (F5_best_table.csv, figure). Runs where the
best profile ran below its cap (e.g. governor thermal throttle 78/72 C above 2000 MHz) are a property of the profile,
counted per bench with the maximum temperatures in F5_best_profile_property.csv; the gated subset (gate failures
and runs with < 3 collector samples removed, both arms) is a SECONDARY analysis, F5_best_table_gated.csv.
Power (rule d): SoC package PPT (software, SMU-reported, not validated): idle median t-15..t-3 s per arm; in-run median.
Cross-session (descriptive, confounded by core count 6c vs 8c, boot and GPU idle state): best and base vs S50 factory
and S50 community, for the cells present in both sessions.
Outputs: data/processed/F5_best_table.csv, F5_best_table_gated.csv, F5_best_profile_property.csv, F5_best_xsession.csv,
         F5_best_gates.csv, plots/F5_best_effects.png,
         plots/F5_control_drift.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (multi, save_multi, PROC, bh, caller, compare_two, footer, holm, load_results, load_timeseries,  # noqa: E402
                    save, summarize)

DROP = ("_sd", "no_metric", "idle_seconds")
# best profile, fixed before the run: env F5_PROFILE="CPU_MHZ CPU_SCALE GPU_MHZ GPU_MV" (default = the 2026-11-11
# choice after S56/S57: CPU 3700/-30 OC + GPU 2200@975 flat; UV fallback was "3500 -25 2000 900")
CPU_MHZ, CPU_SCALE, GPU_CAP, GPU_MV = (int(x) for x in os.environ.get("F5_PROFILE", "3700 -30 2200 975").split())
CPU_GATE = CPU_MHZ - 100      # in-run cpu_mhz_max must reach the applied clock (3400 for 3500)
HEAD = [("cpu_matrixprod_threads", "1", "cpu_bogo_ops_s"), ("cpu_matrixprod_threads", "12", "cpu_bogo_ops_s"),
        ("sysbench_cpu_threads", "6", "sysbench_cpu_events_s"), ("7z_threads", "12", "7z_total_mips"),
        ("stream_threads", "6", "stream_triad_MBps"), ("stream_threads", "12", "stream_triad_MBps"),
        ("openssl_aes256gcm", "12t", "openssl_AES-256-GCM_maxblock_MBps"),
        ("vkpeak", None, "vkpeak_fp32_vec4_G"), ("vkpeak", None, "vkpeak_fp16_vec4_G"),
        ("llama_bench", None, "llama_pp512_tok_s"), ("llama_bench", None, "llama_tg128_tok_s"),
        ("glmark2", None, "glmark2_score"), ("vkmark", None, "vkmark_score")]
EXTRA = [("cpu_matrixprod_threads", "16", "cpu_bogo_ops_s"), ("sysbench_cpu_threads", "8", "sysbench_cpu_events_s"),
         ("sysbench_cpu_threads", "16", "sysbench_cpu_events_s"), ("stream_threads", "6_ccx33", "stream_triad_MBps"),
         ("stream_threads", "8", "stream_triad_MBps"), ("stream_threads", "16", "stream_triad_MBps"),
         ("7z_threads", "16", "7z_total_mips"), ("openssl_aes256gcm", "16t", "openssl_AES-256-GCM_maxblock_MBps")]
CPU_BENCH = ("stressng", "sysbench", "7z", "openssl", "stream")
COL = {"best": "#DD8452", "factory": "0.45", "community": "#4C72B0"}


def sel(t, par, liv, met):
    q = t[(t.parametro == par) & (t.metrica == met)]
    return q if liv is None else q[q.livello == liv]


def build_table(v, gates, s):
    rows = []
    for (par, liv, met), g in v[v.arm.isin(["base", "best"])].groupby(["parametro", "livello", "metrica"]):
        row = {"session": s, "parametro": par, "livello": liv, "metrica": met}
        for lab in ("base", "best"):
            sm = summarize(g[g.arm == lab].valore)
            for k in ("n", "median", "q1", "q3", "ci_lo", "ci_hi", "cv_pct"):
                row[f"{lab}_{k}"] = sm.get(k, np.nan)
        cmp = compare_two(g[g.arm == "base"].valore, g[g.arm == "best"].valore)
        if cmp:
            row["delta_best_vs_base_pct"] = cmp.get("delta_pct", np.nan)
            row.update({k: cmp.get(k, np.nan) for k in ("delta_ci_lo", "delta_ci_hi", "hl_shift", "p_mwu")})
        rows.append(row)
    tab = pd.DataFrame(rows)
    if "delta_best_vs_base_pct" not in tab:
        tab["delta_best_vs_base_pct"] = np.nan
        tab["p_mwu"] = np.nan

    def mask(keys):
        m = pd.Series(False, index=tab.index)
        for par, liv, met in keys:
            m |= (tab.parametro == par) & (tab.metrica == met) & ((tab.livello == liv) if liv else True)
        return m
    head, extra = mask(HEAD), mask(EXTRA)
    tab["family"] = np.where(head, "holm_head", np.where(extra, "bh_8c_extra",
                             np.where(tab.parametro == "lat_mem_rd", "bh_latmem", "bh_other")))
    ok = tab.p_mwu.notna()
    tab.loc[ok & head, "p_holm"] = holm(tab.loc[ok & head, "p_mwu"].to_numpy())
    for fam in ("bh_8c_extra", "bh_latmem", "bh_other"):
        m = ok & (tab.family == fam)
        if m.any():
            tab.loc[m, "q_bh"] = bh(tab.loc[m, "p_mwu"].to_numpy())
    # idle and in-run PPT per arm (descriptive)
    for lab in ("base", "best"):
        g = gates[(gates.arm == lab) & gates.valido]
        for col, met in (("ppt_idle", "soc_ppt_idle_w"), ("ppt_run", "soc_ppt_inrun_w")):
            sm = summarize(g[col].dropna())
            tab = pd.concat([tab, pd.DataFrame([{"session": s, "parametro": "power", "livello": "all runs",
                                                  "metrica": met, f"{lab}_n": sm["n"], f"{lab}_median": sm["median"],
                                                  f"{lab}_q1": sm["q1"], f"{lab}_q3": sm["q3"]}])], ignore_index=True)
    return tab


def main():
    me = caller()
    a = sys.argv[1:]
    s = a[0] if len(a) > 0 else "S60-F5-best"
    s50 = a[1] if len(a) > 1 else "S50-F1b-baselines8g"
    df, path = load_results(s)
    df["arm"] = df.run_id.str.extract(r"^F5-([a-z]+)-")[0]
    df["livello"] = df.livello.astype(str)
    inval = df[~df.valido].drop_duplicates("run_id")
    print(f"runs: {df.run_id.nunique()}  invalid: {len(inval)}")
    if len(inval):
        print(inval[["run_id", "note"]].to_string(index=False))
    ts, _ = load_timeseries(s)

    # ---- per-run gates and power
    g_rows = []
    for r in df.drop_duplicates("run_id").itertuples():
        w = ts[(ts.t_unix >= float(r.t_start) + 2) & (ts.t_unix <= float(r.t_end) - 1)]
        pre = ts[(ts.t_unix >= float(r.t_start) - 15) & (ts.t_unix <= float(r.t_start) - 3)]
        row = {"run_id": r.run_id, "arm": r.arm, "bench": r.bench, "valido": bool(r.valido), "n_s": len(w),
               "sclk_med": w.gpu_sclk_mhz.median(), "vdd_med": w.gpu_vddgfx_mv.median(),
               "cpu_mhz_max_med": w.cpu_mhz_max.median(), "ppt_run": w.gpu_power_sw_w.median(),
               "ppt_idle": pre.gpu_power_sw_w.median() if len(pre) >= 5 else np.nan, "gate": "ok",
               "gpu_edge_max": w.gpu_edge_c.max(), "tctl_max": w.tctl_c.max()}
        if len(w) < 3:                     # both arms (review 11/11 B2): state not checkable by the collector
            row["gate"] = "few_samples"
        elif r.arm == "best":
            if r.bench in ("vkpeak", "llama") and not (row["sclk_med"] >= GPU_CAP - 15 and row["vdd_med"] <= GPU_MV + 10):
                row["gate"] = "gpu_state"
            elif r.bench in CPU_BENCH and not row["cpu_mhz_max_med"] >= CPU_GATE:
                row["gate"] = "cpu_clock"
        g_rows.append(row)
    gates = pd.DataFrame(g_rows)
    os.makedirs(PROC, exist_ok=True)
    gates.to_csv(os.path.join(PROC, "F5_best_gates.csv"), index=False)
    print("gate failures:", gates[gates.gate != "ok"].groupby(["arm", "bench", "gate"]).size().to_dict())
    # Review 11/11 B2: PRIMARY result = every valid run (only runs whose state cannot be checked are dropped, both
    # arms); runs where the best profile ran below its cap (governor thermal throttle 78/72 C above 2000 MHz, or CPU
    # clock below the applied point) are a PROPERTY of the profile: counted and reported, and the gated subset is a
    # SECONDARY analysis (F5_best_table_gated.csv).
    # runs shorter than ~3 s (STREAM) have < 3 collector samples: their state is covered by the runner's condition
    # readback only, so they stay in the primary result and leave the gated (secondary) one, in both arms
    bad = set(gates[gates.gate != "ok"].run_id)
    prop = gates[gates.valido].groupby(["arm", "bench"]).agg(
        runs=("run_id", "count"), below_cap=("gate", lambda g: int((g.isin(["gpu_state", "cpu_clock"])).sum())),
        gpu_edge_max=("gpu_edge_max", "max"), tctl_max=("tctl_max", "max")).reset_index()
    prop.to_csv(os.path.join(PROC, "F5_best_profile_property.csv"), index=False)
    print(prop.to_string(index=False))

    def valid_set(excl):
        x = df[df.valido & ~df.metrica.str.endswith(DROP) & ~df.run_id.isin(excl)].copy()
        zero = x[x.bench.eq("vkpeak")].groupby("metrica").valore.max()
        return x[~x.metrica.isin(zero[zero <= 0].index)]

    tab_g = build_table(valid_set(bad), gates, s)
    tab_g.to_csv(os.path.join(PROC, "F5_best_table_gated.csv"), index=False)
    v = valid_set(set())

    tab = build_table(v, gates, s)
    tab.to_csv(os.path.join(PROC, "F5_best_table.csv"), index=False)
    with pd.option_context("display.width", 240, "display.max_rows", 300):
        cols = ["family", "parametro", "livello", "metrica", "base_n", "base_median", "best_n", "best_median",
                "delta_best_vs_base_pct", "delta_ci_lo", "delta_ci_hi", "p_holm", "q_bh"]
        print(tab[tab.parametro != "lat_mem_rd"].reindex(columns=cols)
              .to_string(index=False, float_format=lambda f: f"{f:.4g}"))

    # ---- cross-session vs S50 (6c factory / community)
    xrows, rpath = [], None
    try:
        r50, rpath = load_results(s50)
        r50 = r50[r50.valido & ~r50.metrica.str.endswith(DROP)].copy()
        r50["livello"] = r50.livello.astype(str)
        r50["baseline"] = r50.run_id.str.extract(r"^F1b-([a-z]+)-")[0].map({"comm": "community", "fact": "factory"})
        for arm in ("best", "base"):
            cur = v[v.arm == arm]
            for (par, liv, met), g in cur.groupby(["parametro", "livello", "metrica"]):
                if par == "lat_mem_rd":
                    continue
                for lab in ("factory", "community"):
                    x0 = r50[(r50.baseline == lab) & (r50.parametro == par) & (r50.livello == liv) &
                             (r50.metrica == met)].valore
                    if not len(x0):
                        continue
                    cmp = compare_two(x0, g.valore)
                    xrows.append({"arm": arm, "vs": lab, "parametro": par, "livello": liv, "metrica": met,
                                  "n_ref": len(x0), "median_ref": np.median(x0), "n": len(g),
                                  "median": g.valore.median(),
                                  **{k: cmp.get(k, np.nan) for k in ("delta_pct", "delta_ci_lo", "delta_ci_hi")}})
    except Exception as e:  # noqa: BLE001
        print(f"S50 not loaded: {e}")
    xt = pd.DataFrame(xrows)
    xt.to_csv(os.path.join(PROC, "F5_best_xsession.csv"), index=False)

    # ---- figure
    keys = [k for k in HEAD + EXTRA if len(sel(tab, *k)) and sel(tab, *k).delta_best_vs_base_pct.notna().any()]
    if keys:
        figs, axs = multi(2, (8.5, 0.42 * len(keys) + 2.2))
        lab_y = [m.replace("_", " ") + (f" [{l}]" if l else "") + ("  (8c extra)" if (p, l, m) in EXTRA else "")
                 for p, l, m in keys]
        used = set()
        for i, k in enumerate(keys):
            q = sel(tab, *k).iloc[0]
            par, liv, met = k
            ss = v[(v.parametro == par) & (v.metrica == met) & v.arm.isin(["base", "best"])]
            used |= set((ss if liv is None else ss[ss.livello == liv]).run_id)
            infam = k in HEAD
            sig = infam and np.isfinite(q.get("p_holm", np.nan)) and q.p_holm < 0.05
            axs[0].errorbar(q.delta_best_vs_base_pct, i,
                            xerr=[[q.delta_best_vs_base_pct - q.delta_ci_lo], [q.delta_ci_hi - q.delta_best_vs_base_pct]],
                            fmt="o" if infam else "D", capsize=3, color=COL["best"],
                            mfc=COL["best"] if sig else "white", mew=1.2)
        axs[0].axvline(0, color="0.5", lw=.8)
        axs[0].set_yticks(range(len(keys)), lab_y, fontsize=7)
        axs[1].set_yticks(range(len(keys)), lab_y, fontsize=7)
        for ax in axs:
            ax.set_ylabel("metric [benchmark setting]")
        axs[0].set_xlabel("best vs Stock-community 8c, same session [%] (bootstrap 95 % CI)\n"
                          "circle filled = Holm p < 0.05 (family = 13 S50 headline metrics); diamond = 8c extra "
                          "(BH family, not in Holm)", fontsize=7.5)
        axs[0].set_title("in-session, interleaved", fontsize=9)
        if len(xt):
            b = xt[xt.arm == "best"]
            for j, lab in enumerate(("factory", "community")):
                for i, k in enumerate(keys):
                    q = sel(b[b.vs == lab], *k)
                    if len(q):
                        q = q.iloc[0]
                        axs[1].errorbar(q.delta_pct, i + (j - .5) * .25,
                                        xerr=[[q.delta_pct - q.delta_ci_lo], [q.delta_ci_hi - q.delta_pct]],
                                        fmt="o", capsize=3, color=COL[lab], label=f"vs S50 {lab} (6c)" if i == 0 else None)
            axs[1].axvline(0, color="0.5", lw=.8)
            axs[1].set_xlabel("best vs S50 baselines [%], across sessions (descriptive;\n"
                              "6c vs 8c, boot and GPU idle state differ)", fontsize=7.5)
            axs[1].set_title("best vs S50 factory / community", fontsize=9)
            axs[1].legend(fontsize=7, frameon=False)
        for ax in axs:
            ax.tick_params(labelsize=7)
            ax.grid(axis="x", color="0.92", lw=.6)
        save_multi(figs, axs, ['F5_best_effects_in_session.png', 'F5_best_effects_vs_s50.png'], [path] + ([rpath] if rpath else []), f"{len(used)} runs (left panel)", me, context=f"{s}: 'Max sustained' (CPU {CPU_MHZ}/{CPU_SCALE}, GPU {GPU_CAP}@{GPU_MV} flat, 40 CU, 8 GB) vs baselines, "
                     "n = 10 per cell")

    cc = v[v.parametro == "control"].sort_values("ordine")
    if len(cc):
        fig, ax = plt.subplots(figsize=(8, 3.3))
        ax.plot(cc.ordine, 100 * (cc.valore / cc.valore.median() - 1), "o-", ms=3, color="0.3",
                label=f"control, Stock-community state (median {cc.valore.median():.0f})")
        ax.axhline(0, color="0.5", lw=.8)
        ax.set_xlabel("run order in session")
        ax.set_ylabel("control vs own median (%)")
        ax.set_title(f"{s}: interleaved stock control, matrixprod 12 t", fontsize=9)
        ax.legend(fontsize=7)
        footer(fig, [path], len(cc), me)
        print(save(fig, "F5_control_drift.png"))


if __name__ == "__main__":
    main()
