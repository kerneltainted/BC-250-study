#!/usr/bin/env python3
"""How much board time produced the dataset (paper: data section and description).

Usage: campaign_hours.py
Input: every data/raw/S*/ session.
  - timeseries.csv (1 Hz collector, NUL tails of hung sessions stripped): collector samples = seconds the board was
    under the measurement harness (watchdog + collector running), and the first-to-last span of the session.
  - results.csv: runs (unique run_id), valid runs (valido == true), and benchmark time = sum over runs of
    t_end - t_start (sessions whose results.csv lacks t_start/t_end count runs but no benchmark time).
Sessions without a results.csv (supervised scripts: V-f descents, unlocks, FurMark, traces) count in the collector
hours only. Sessions still running when this is generated count up to their last pulled sample.
Outputs: data/processed/campaign_hours.csv (per session), data/processed/campaign_hours_total.csv
"""
import glob
import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW  # noqa: E402


def collector(sdir):
    p = os.path.join(sdir, "timeseries.csv")
    if not os.path.exists(p):
        return 0, np.nan, np.nan
    raw = open(p, "rb").read().replace(b"\0", b"")
    t = pd.to_numeric(pd.read_csv(io.BytesIO(raw), usecols=["t_unix"], on_bad_lines="skip")["t_unix"],
                      errors="coerce").dropna()
    t = t[t > 1.6e9]
    if t.empty:
        return 0, np.nan, np.nan
    return int(t.round().nunique()), float(t.min()), float(t.max())


def runs(sdir):
    p = os.path.join(sdir, "results.csv")
    if not os.path.exists(p):
        return 0, 0, np.nan
    raw = open(p, "rb").read().replace(b"\0", b"")
    head = raw.split(b"\n", 1)[0]
    if not head.startswith(b"run_id,"):   # S02-F1c: header missing (see common.load_results)
        df = pd.read_csv(io.BytesIO(raw), header=None, on_bad_lines="skip")
        return int(df[0].nunique()), int(df[df[9].astype(str).str.lower() == "true"][0].nunique()), np.nan
    df = pd.read_csv(io.BytesIO(raw), on_bad_lines="skip")
    n = int(df["run_id"].nunique())
    nv = int(df[df["valido"].astype(str).str.lower() == "true"]["run_id"].nunique())
    if "t_start" not in df or "t_end" not in df:
        return n, nv, np.nan
    r = df.groupby("run_id")[["t_start", "t_end"]].first().apply(pd.to_numeric, errors="coerce").dropna()
    return n, nv, float((r["t_end"] - r["t_start"]).clip(lower=0).sum())


def main():
    rows = []
    for sdir in sorted(glob.glob(os.path.join(RAW, "S*"))):
        if not os.path.isdir(sdir):
            continue
        n_s, t0, t1 = collector(sdir)
        n, nv, bench_s = runs(sdir)
        rows.append({"session": os.path.basename(sdir), "collector_h": n_s / 3600,
                     "span_h": (t1 - t0) / 3600 if t1 == t1 else np.nan,
                     "first_sample_utc": pd.to_datetime(t0, unit="s").strftime("%Y-%m-%d %H:%M") if t0 == t0 else "",
                     "runs": n, "valid_runs": nv, "benchmark_h": bench_s / 3600 if bench_s == bench_s else np.nan})
    tab = pd.DataFrame(rows)
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "campaign_hours.csv"), index=False)
    first = tab.loc[tab.first_sample_utc != "", "first_sample_utc"]
    tot = pd.DataFrame([{
        "sessions": len(tab), "sessions_with_collector": int((tab.collector_h > 0).sum()),
        "collector_h": tab.collector_h.sum(), "collector_days": tab.collector_h.sum() / 24,
        "benchmark_h": tab.benchmark_h.sum(skipna=True),
        "sessions_with_benchmark_time": int(tab.benchmark_h.notna().sum()),
        "runs": int(tab.runs.sum()), "valid_runs": int(tab.valid_runs.sum()),
        "first_sample_utc": first.min(), "last_session": tab.session.iloc[-1]}])
    tot.to_csv(os.path.join(PROC, "campaign_hours_total.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(tab.round(2).to_string(index=False))
        print(tot.round(1).T.to_string(header=False))


if __name__ == "__main__":
    main()
