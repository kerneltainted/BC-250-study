#!/usr/bin/env python3
"""Phase 2.3 — CU/WGP health test and 24/32/40 CU routing.

Usage (root, systemd unit, watchdog active): cu_test.py SESSION_DIR
Conditions: GPU governor STOPPED (single register/SMU user) -> firmware default 1500 MHz @ 831 mV.
Writes go through bc250-cu-live-manager (umr wrapper with LLVM-22 compat lib).
Steps: reference 24 CU -> each extra WGP alone (stock + 1 WGP) -> 32 CU -> 40 CU (healthy WGPs only).
Every step: apply -> readback (routed CU count from the dashboard) -> memtest_vulkan 120 s + vkpeak
-> stock-dispatch -> readback 24. Final: stock-dispatch, readback, governor restarted.
"""
import csv
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runner  # noqa: E402
from sensors import Sensors  # noqa: E402

MGR = "/usr/local/bin/bc250-cu-live-manager"
ENV = {**os.environ, "UMR": "/home/user/bc250-tools/bin/umr", "TERM": "dumb"}
EXTRA = [f"{se}.{sh}.{w}" for w in (3, 4) for se in (0, 1) for sh in (0, 1)]


def mgr(*args):
    r = subprocess.run([MGR, "--yes", *args], capture_output=True, text=True, env=ENV, timeout=120)
    return r.returncode, re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr)


def routed_cus():
    _, out = mgr("status")
    m = re.search(r"CUs active & routed\s*:\s*(\d+)/40", out)
    spi = re.findall(r"\|\s*SE\d\.SH\d\s*\|.*?\|\s*(0x[0-9a-f]+)\s*\|", out)
    return (int(m.group(1)) if m else None), spi


def governor_active():
    return subprocess.run(["systemctl", "is-active", "--quiet", "cyan-skillfish-governor-smu"]).returncode == 0


def main():
    sess = sys.argv[1]
    os.makedirs(os.path.join(sess, "runs"), exist_ok=True)
    logf = open(os.path.join(sess, "cu_test.log"), "a")

    def log(msg):
        logf.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")
        logf.flush()

    if governor_active() or not runner.hb_fresh() or runner.aborted():
        log("REFUSED: governor active, watchdog stale or abort latched")
        sys.exit(2)
    sens = Sensors()
    res = os.path.join(sess, "results.csv")
    new = not os.path.exists(res) or os.path.getsize(res) == 0
    rf = open(res, "a", newline="")
    w = csv.DictWriter(rf, fieldnames=runner.FIELDS)
    if new:
        w.writeheader()
        rf.flush()
    sh = runner.script_hash()
    order = [0]
    summary = {"wgp": {}, "configs": {}}

    def validate(tag, label):
        ok_all = True
        for bench, a in (("memtest", {"seconds": 120}), ("vkpeak", {})):
            if runner.aborted() or not runner.hb_fresh():
                return False
            runner.cooldown(sens, {"min_s": 10, "tctl_c": 50, "gpu_c": 50, "max_wait_s": 600}, logf)
            cell = {"run_id": f"F2c-{tag}-{bench}", "bench": bench, "parametro": "cu_routing", "livello": label,
                    "rep": 1, "args": a}
            ok, metrics, note = runner.execute(cell, sess, "F2c", order[0], 17, sh, w, True)
            rf.flush()
            order[0] += 1
            log(f"  {cell['run_id']} ok={ok} {note} {[(m, round(v, 1)) for m, v in metrics][:3]}")
            ok_all = ok_all and ok
            if not ok:
                break
        return ok_all

    def step(tag, label, apply_args, expect):
        rc, out = mgr("stock-dispatch")
        n0, _ = routed_cus()
        if n0 != 24:
            log(f"{tag}: stock readback {n0} != 24 -> stop")
            return None
        if apply_args:
            rc, out = mgr(*apply_args)
            log(f"{tag}: apply {apply_args} rc={rc}")
        n, spi = routed_cus()
        log(f"{tag}: readback routed={n} spi={spi}")
        if n != expect:
            log(f"{tag}: readback mismatch (expected {expect})")
            mgr("stock-dispatch")
            return None
        ok = validate(tag, label)
        rc, _ = mgr("stock-dispatch")
        n2, _ = routed_cus()
        log(f"{tag}: result ok={ok}; restore stock readback={n2}")
        return ok

    try:
        log(f"start; initial routed={routed_cus()}")
        summary["configs"]["24"] = step("cu24-ref", "24CU", [], 24)
        for wgp in EXTRA:
            if runner.aborted():
                break
            summary["wgp"][wgp] = step(f"wgp-{wgp}", f"26CU+{wgp}", ["enable-wgp", wgp], 26)
            json.dump(summary, open(os.path.join(sess, "cu_summary.json"), "w"), indent=1)
        good3 = [x for x in EXTRA if x.endswith(".3") and summary["wgp"].get(x)]
        good4 = [x for x in EXTRA if x.endswith(".4") and summary["wgp"].get(x)]
        if len(good3) == 4 and not runner.aborted():
            summary["configs"]["32"] = step("cu32", "32CU", ["enable-wgp", *good3], 32)
        if len(good3) + len(good4) == 8 and not runner.aborted():
            summary["configs"]["40"] = step("cu40", "40CU", ["enable", "all"], 40)
        elif good3 or good4 and not runner.aborted():
            k = 24 + 2 * (len(good3) + len(good4))
            summary["configs"][str(k)] = step(f"cu{k}", f"{k}CU", ["enable-wgp", *good3, *good4], k)
        json.dump(summary, open(os.path.join(sess, "cu_summary.json"), "w"), indent=1)
    finally:
        mgr("stock-dispatch")
        log(f"final stock-dispatch readback={routed_cus()}")
        subprocess.run(["systemctl", "start", "cyan-skillfish-governor-smu"])
        time.sleep(5)
        log(f"restore: governor_active={governor_active()}")
        json.dump({"finished": True, "aborted": runner.aborted(), "summary": summary},
                  open(os.path.join(sess, "runner_status.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
