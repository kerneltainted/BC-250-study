#!/usr/bin/env python3
"""Long burns (paper §10): S69 (Max sustained with vkmark, hung), S71 (Max sustained, watchdog abort), S72 (Balanced,
passed), and S80 (Graphics point with vkmark) when present.

Usage: f9_burns.py
Input: data/raw/<S>/{results.csv, runner.log, runner_status.json, timeseries.csv} (NUL tails stripped).
Per session: runs valid/invalid (runner.log), duration (first to last collector sample), Tctl / GPU edge max, p99,
median, SoC PPT max and median, 1-s GPU edge samples >= 72 C; per metric (valido == true): n, median, CV %.
Outputs: data/processed/F9_burns.csv, data/processed/F9_burns_metrics.csv
"""
import io
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW  # noqa: E402

SESSIONS = ["S69-F9-burn", "S71-F9b-burn-compute", "S72-F9c-burn-balanced", "S80-F9d-burn-gfxpoint",
            "S85-F9d-burn-gfxpoint2"]
METRICS = ["cpu_bogo_ops_s", "llama_pp512_tok_s", "llama_tg128_tok_s", "vkpeak_fp32_vec4_G", "7z_total_mips",
           "stream_triad_MBps", "vkmark_score"]


def csv(path):
    raw = open(path, "rb").read().replace(b"\0", b"")
    return pd.read_csv(io.StringIO(raw.decode()))


def main():
    rows, mrows = [], []
    for s in SESSIONS:
        d = os.path.join(RAW, s)
        if not os.path.isdir(d):
            print(f"skip {s} (not present)")
            continue
        log = open(os.path.join(d, "runner.log"), "rb").read().replace(b"\0", b"").decode(errors="replace")
        v_ok, v_bad = len(re.findall(r"valid=True", log)), len(re.findall(r"valid=False", log))
        st = json.load(open(os.path.join(d, "runner_status.json")))
        ts = csv(os.path.join(d, "timeseries.csv"))
        ts = ts[pd.to_numeric(ts["t_unix"], errors="coerce").notna()].astype({"t_unix": float})
        for c in ("tctl_c", "gpu_edge_c", "gpu_power_sw_w"):
            ts[c] = pd.to_numeric(ts[c], errors="coerce")
        dt = ts["t_unix"].diff().dropna()
        rows.append({"session": s, "runs_valid": v_ok, "runs_invalid": v_bad, "finished": st.get("finished"),
                     "aborted": st.get("aborted"), "hours": (ts["t_unix"].iloc[-1] - ts["t_unix"].iloc[0]) / 3600,
                     # load hours: 1-Hz sample gaps >= 60 s are interruptions (S85: operator power cycle, 1.48 h)
                     "hours_active": dt[dt < 60].sum() / 3600, "gap_hours": dt[dt >= 60].sum() / 3600,
                     "tctl_max": ts["tctl_c"].max(), "tctl_p99": ts["tctl_c"].quantile(0.99),
                     "tctl_median": ts["tctl_c"].median(), "edge_max": ts["gpu_edge_c"].max(),
                     "edge_p99": ts["gpu_edge_c"].quantile(0.99), "edge_median": ts["gpu_edge_c"].median(),
                     "edge_samples_ge72": int((ts["gpu_edge_c"] >= 72).sum()),
                     "ppt_max": ts["gpu_power_sw_w"].max(), "ppt_median": ts["gpu_power_sw_w"].median()})
        r = csv(os.path.join(d, "results.csv"))
        r = r[r["valido"].astype(str).str.lower() == "true"]
        for m in METRICS:
            x = r[r["metrica"] == m]["valore"]
            if len(x):
                mrows.append({"session": s, "metric": m, "n": len(x), "median": x.median(),
                              "cv_pct": 100 * x.std(ddof=1) / x.mean() if len(x) > 1 else float("nan")})
    os.makedirs(PROC, exist_ok=True)
    a, b = pd.DataFrame(rows), pd.DataFrame(mrows)
    a.to_csv(os.path.join(PROC, "F9_burns.csv"), index=False)
    b.to_csv(os.path.join(PROC, "F9_burns_metrics.csv"), index=False)
    print(a.round(2).to_string(index=False))
    print(b.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
