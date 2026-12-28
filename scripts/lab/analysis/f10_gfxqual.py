#!/usr/bin/env python3
"""Graphics qualification counts and bounds (paper §11.1): vkmark runs per profile, hangs, per-run and per-hour upper
bounds, Clopper-Pearson CIs and one-sided Fisher exact tests (Max sustained vs the other profiles).

Usage: f10_gfxqual.py
Input: data/raw/<S>/results.csv (vkmark_score rows, valido == true; NUL tails of hung sessions stripped), S57-S85.
       S57 has no results.csv row for its 2 vkmark runs (supervised qualification, data/raw/S57-F2g-gpuhi/gfxqual/).
       Hangs (the run in progress when the board died never reaches results.csv): S69 4th vkmark run, S74 11th run, S84 8th run (F10-vkmark-B-r31)
       (docs/rca/2026-11-13_hangs_rca.md, runner.log of each session).
Outputs: data/processed/F10_gfxqual.csv (per profile), data/processed/F10_gfxqual_tests.csv
"""
import io
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta, fisher_exact

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW  # noqa: E402

# (session, livello filter or None, profile)
SOURCES = [("S60-F5-best", "best", "max_sustained"), ("S69-F9-burn", None, "max_sustained"),
           ("S74-F10-gfxhang-b", "max2200", "max_sustained"),
           ("S73-F10-gfxhang-a", "gfx2000", "graphics_point"), ("S77-F10-gfxqual60", "gfx2000", "graphics_point"),
           ("S79-F10-gfxqual60", "gfx2000", "graphics_point"),
           ("S80-F9d-burn-gfxpoint", None, "graphics_point"), ("S85-F9d-burn-gfxpoint2", None, "graphics_point"),
           ("S73-F10-gfxhang-a", "base", "stock_community"), ("S60-F5-best", "base", "stock_community"),
           # E1 (2026-11-14, operator present): the two components of Max sustained crossed, 35 runs per arm interleaved
           ("S81-F10-e1-cpugpu", "gpu2200cpu3500", "e1_gpu2200_cpu3500"),
           ("S81-F10-e1-cpugpu", "gpu2000cpu3700", "e1_gpu2000_cpu3700"),
           # E1b (S84, same design, second block; resumed after the hang from results.csv)
           ("S84-F10-e1b-cpugpu", "gpu2200cpu3500", "e1_gpu2200_cpu3500"),
           ("S84-F10-e1b-cpugpu", "gpu2000cpu3700", "e1_gpu2000_cpu3700")]
# runs that completed without a hang but are not valido == true in results.csv: S57 (supervised, outside
# results.csv); S80 F9d-vkmark-r38 (completed, score 20534, marked invalid by a pre-run readback glitch: GPU 6 MHz)
EXTRA_VALID = {"max_sustained": [("S57-F2g-gpuhi", 2)], "graphics_point": [("S80-F9d-burn-gfxpoint", 1)]}
HANGS = {"max_sustained": [("S69-F9-burn", 1), ("S74-F10-gfxhang-b", 1)],
         # S84 F10-vkmark-B-r31 (8th run of S84): gfx ring timeout in scene shading=phong, board down until power cycle
         "e1_gpu2000_cpu3700": [("S84-F10-e1b-cpugpu", 1)]}
PROFILE = {"max_sustained": "CPU 3700/-30 + GPU 2200@975 flat", "graphics_point": "CPU 3500/-25 + GPU 2000@900 flat",
           "stock_community": "Stock-community", "e1_gpu2200_cpu3500": "E1: CPU 3500/-25 + GPU 2200@975 flat",
           "e1_gpu2000_cpu3700": "E1: CPU 3700/-30 + GPU 2000@900 flat"}
E1 = ["e1_gpu2200_cpu3500", "e1_gpu2000_cpu3700"]


def vk(session):
    raw = open(os.path.join(RAW, session, "results.csv"), "rb").read().replace(b"\0", b"")
    df = pd.read_csv(io.StringIO(raw.decode()))
    df = df[(df["metrica"] == "vkmark_score") & (df["valido"].astype(str).str.lower() == "true")].copy()
    df["session"] = session
    # S60 encodes the arm in the run id (F5-best-vkmark-r03); the F10 sessions in livello
    arm = df["run_id"].str.split("-").str[1]
    df["arm"] = np.where(arm.isin(["best", "base"]), arm, df["livello"])
    return df


def cp(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def main():
    rows, runs = [], []
    for s, arm, prof in SOURCES:
        d = vk(s)
        if arm:
            d = d[d["arm"] == arm]
        d["profile"] = prof
        runs.append(d)
    runs = pd.concat(runs)
    for prof, g in runs.groupby("profile", sort=False):
        valid = len(g) + sum(n for _, n in EXTRA_VALID.get(prof, []))
        hangs = sum(n for _, n in HANGS.get(prof, []))
        n = valid + hangs
        dur = (g["t_end"] - g["t_start"]).median() if "t_end" in g else np.nan
        lo, hi = cp(hangs, n)
        rows.append({"profile": prof, "definition": PROFILE[prof], "runs": n, "valid": valid, "hangs": hangs,
                     "sessions": " ".join(f"{s.split('-')[0]}:{len(x)}" for s, x in g.groupby("session", sort=False)),
                     "score_median": g["valore"].median(), "run_s_median": dur,
                     "cp95_lo": lo, "cp95_hi": hi, "rule_of_three_per_run": 3 / n if hangs == 0 else np.nan,
                     "vkmark_hours": n * dur / 3600 if dur == dur else np.nan,
                     "rule_of_three_per_hour": 3 / (n * dur / 3600) if hangs == 0 and dur == dur else np.nan})
    tab = pd.DataFrame(rows)
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F10_gfxqual.csv"), index=False)
    print(tab.round(4).to_string(index=False))
    t = tab.set_index("profile")
    ms = t.loc["max_sustained"]
    tests = []
    others = {"graphics_point": t.loc[["graphics_point"]], "stock_community": t.loc[["stock_community"]],
              "all_other_non_e1": t.drop(index=["max_sustained"] + [e for e in E1 if e in t.index])}
    for name, o in others.items():
        k2, n2 = int(o["hangs"].sum()), int(o["runs"].sum())
        p = fisher_exact([[ms["hangs"], ms["runs"] - ms["hangs"]], [k2, n2 - k2]], alternative="greater")[1]
        tests.append({"comparison": f"max_sustained vs {name}", "a": f"{ms['hangs']}/{ms['runs']}",
                      "b": f"{k2}/{n2}", "fisher_one_sided_p": p})
    # E1: does each component alone reproduce the hangs? One-sided Fisher of each arm vs the Graphics point (which
    # differs from arm A only in the GPU point and from arm B only in the CPU point), and arm vs Max sustained.
    gp = t.loc["graphics_point"]
    for e in [e for e in E1 if e in t.index]:
        a = t.loc[e]
        for name, b in (("graphics_point", gp), ("max_sustained", ms)):
            alt = "greater" if name == "graphics_point" else "less"
            p = fisher_exact([[a["hangs"], a["runs"] - a["hangs"]], [b["hangs"], b["runs"] - b["hangs"]]],
                             alternative=alt)[1]
            tests.append({"comparison": f"{e} vs {name} ({alt})", "a": f"{a['hangs']}/{a['runs']}",
                          "b": f"{b['hangs']}/{b['runs']}", "fisher_one_sided_p": p})
    # Post hoc (after the S84 hang): pool by CPU point across the two GPU points. CPU 3700/-30 = Max sustained + E1
    # arm B; CPU 3500/-25 = Graphics point + E1 arm A. Not a pre-registered test; reported as such in §11.1.
    pools = {"cpu3700": ["max_sustained", "e1_gpu2000_cpu3700"], "cpu3500": ["graphics_point", "e1_gpu2200_cpu3500"]}
    if all(x in t.index for v in pools.values() for x in v):
        k = {c: int(t.loc[v, "hangs"].sum()) for c, v in pools.items()}
        n = {c: int(t.loc[v, "runs"].sum()) for c, v in pools.items()}
        p = fisher_exact([[k["cpu3700"], n["cpu3700"] - k["cpu3700"]], [k["cpu3500"], n["cpu3500"] - k["cpu3500"]]],
                         alternative="greater")[1]
        tests.append({"comparison": "post hoc: CPU 3700/-30 (both GPU points) vs CPU 3500/-25 (both GPU points)",
                      "a": f"{k['cpu3700']}/{n['cpu3700']}", "b": f"{k['cpu3500']}/{n['cpu3500']}",
                      "fisher_one_sided_p": p})
    tt = pd.DataFrame(tests)
    tt.to_csv(os.path.join(PROC, "F10_gfxqual_tests.csv"), index=False)
    print(tt.to_string(index=False))


if __name__ == "__main__":
    main()
