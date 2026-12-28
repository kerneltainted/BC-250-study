#!/usr/bin/python3 -I
"""Phase 2.4 — CPU SMU access with explicit apply / readback / restore (run as root on the target).

Uses the audited bc250_smu_oc payload shipped by BC250 Control Center (root-owned zip, sha256 checked),
the same SMU messages as bc250-apply / bc250-detect, but one explicit step at a time and logged.

  cpu_smu.py LOG status                     read-only SMU queries: test message, CPU/GPU VID, per-core MHz
  cpu_smu.py LOG apply FREQ SCALE TEMP      CPU+GPU max temp, extra voltage off, F-VID scale, max boost clk
  cpu_smu.py LOG restore                    bc250-detect revert_defaults(): 3500 MHz, scale 0, extra
                                            voltage on (flag False), CPU/GPU max temp 100

Safety (CLAUDE.md rules 2, 4, 6): refuses to run while the GPU governor (cyan-skillfish-governor-smu) is
active; holds the Control Center SMU run lock; FREQ > 3500 requires --oc; estimated VID (upstream model)
must stay <= VID_CAP_MV. There is no SMU getter for scale or boost clock: readback = measured VID and core
clocks (take them under load). All values are runtime only: a reboot / power cycle restores stock.
"""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

VENDOR_ZIP = "/usr/libexec/bc250-control-center/lib/bc250_smu_oc_vendor.zip"
VENDOR_SHA256 = "96bfc2a27587cf9aa261a447670814c0b249eaab1631f747e18e99684bfe6840"
RUN_LOCK = "/run/bc250-smu-run.lock"
GOVERNOR = "cyan-skillfish-governor-smu"
VID_CAP_MV = 1250          # project cap for this phase (community hard ceiling 1325 mV)
STOCK_MHZ = 3500


def est_vid(freq, scale):
    """Upstream bc250_detect.vid_predict (guidance only, measured VID is the readback)."""
    p = -1.519 + scale * 0.004325
    q = 2800.0 - scale * 10.0
    return round(0.0003 * freq * freq + p * freq + q)


def smu():
    with open(VENDOR_ZIP, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != VENDOR_SHA256:
            raise SystemExit("vendor zip hash mismatch: refusing")
    sys.path.insert(0, VENDOR_ZIP)
    from bc250_smu import Bc250Smu  # noqa: E402
    s = Bc250Smu(use_flock=True)
    s.check_test_message()
    return s


def read(s):
    return {"cpu_vid_mv": int(s.q3_0x36_get_current_cpu_voltage()),
            "gpu_vid_mv": int(s.q3_0x37_get_current_gpu_voltage()),
            "core_mhz": [int(s.q3_0x43_get_core_freq(i)) for i in range(8)]}


def main():
    a = [x for x in sys.argv[1:] if x != "--oc"]
    oc = "--oc" in sys.argv
    if len(a) < 2:
        raise SystemExit(__doc__)
    log, cmd, args = a[0], a[1], a[2:]
    if os.geteuid() != 0:
        raise SystemExit("run as root")
    for unit in (GOVERNOR, "bc250-govfixed"):     # bc250-govfixed = gpu_state.py fixed-point governor instance
        if subprocess.run(["systemctl", "is-active", "-q", unit]).returncode == 0:
            raise SystemExit(f"{unit} is active: stop it first (one SMU tool at a time)")
    rec = {"t": time.time(), "cmd": cmd, "args": args}
    if cmd == "apply":
        freq, scale, temp = map(int, args)
        if not (3100 <= freq <= 4200) or (freq > STOCK_MHZ and not oc):
            raise SystemExit("frequency out of range (above 3500 MHz needs --oc)")
        if not (-50 <= scale <= 0) or not (70 <= temp <= 90):
            raise SystemExit("scale must be -50..0, temperature 70..90")
        if est_vid(freq, scale) > VID_CAP_MV:
            raise SystemExit(f"estimated VID {est_vid(freq, scale)} mV > cap {VID_CAP_MV} mV")
        rec["est_vid_mv"] = est_vid(freq, scale)
    elif cmd not in ("status", "restore"):
        raise SystemExit(__doc__)
    fd = os.open(RUN_LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        s = smu()
        rec["before"] = read(s)
        if cmd == "apply":
            s.q3_0x8b_set_cpu_max_temperature(temp)
            s.q3_0x8c_set_gpu_max_temperature(temp)
            s.disable_extra_cpu_gpu_voltage(True)
            s.q3_0x50_scale_f_vid_curve(scale)
            s.q3_0x8f_set_max_cpu_boost_clk(freq)
        elif cmd == "restore":
            s.q3_0x8f_set_max_cpu_boost_clk(STOCK_MHZ)
            s.q3_0x50_scale_f_vid_curve(0)
            s.disable_extra_cpu_gpu_voltage(False)
            s.q3_0x8b_set_cpu_max_temperature(100)
            s.q3_0x8c_set_gpu_max_temperature(100)
        if cmd != "status":
            time.sleep(1)
            rec["after"] = read(s)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    line = json.dumps(rec)
    print(line)
    with open(log, "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
