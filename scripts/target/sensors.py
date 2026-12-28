"""Sensor discovery and reading for the BC-250 (hwmon + amdgpu sysfs). Read-only.

Note: amdgpu hwmon reads (temp/power/freq/voltage) go through the driver's SMU
path. The Control Center and the governor already poll them; we read at <= 2 Hz.
We never read pp_dpm_sclk / gpu_busy_percent as metrics (known unreliable).
"""
import glob
import os
import re
import time

RUN_DIR = "/run/bc250-atlas"
# User-agreed abort threshold (2026-11-04). An env override may only LOWER it (used to test the abort path).
# 2026-11-07: lowered 80 -> 75 C after the user reported a board protection shutdown at 75 C under FurMark
# (sensor unknown; S13 reached GPU edge 80 C without shutdown, so it is likely hotspot/GDDR6, not exposed).
# 2026-11-11: back to 80 C by user decision, after a supervised 120 s burst at 3900 MHz / 1212 mV reached Tctl 78 C
# with no board protection (board_t1 = CPU temperature, board_t2/t3 ~26 C). Hard cap 80 C (CLAUDE.md rule 12); the
# env can only lower it. BC250_WD_SUPERVISED is kept for compatibility and no longer changes anything.
_CAP = 80.0
THRESHOLD_C = min(_CAP, float(os.environ.get("BC250_WD_THRESHOLD_C", "80")))


def _rd(path):
    with open(path) as f:
        return f.read().strip()


def find_hwmon(name):
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            if _rd(h + "/name") == name:
                return h
        except OSError:
            pass
    return None


def find_card():
    for c in sorted(glob.glob("/sys/class/drm/card[0-9]")):
        if os.path.exists(c + "/device/pp_od_clk_voltage"):
            return c + "/device"
    return None


class Sensors:
    """Resolves sensor paths once; read() returns a dict of floats (None on error)."""

    def __init__(self):
        k10 = find_hwmon("k10temp")
        amd = find_hwmon("amdgpu")
        nct = find_hwmon("nct6686") or find_hwmon("nct6687")
        nvme = find_hwmon("nvme")
        self.card = find_card()
        self.paths = {}
        if k10:
            self.paths["tctl_c"] = (k10 + "/temp1_input", 1e-3)
        if amd:
            self.paths["gpu_edge_c"] = (amd + "/temp1_input", 1e-3)
            self.paths["gpu_sclk_mhz"] = (amd + "/freq1_input", 1e-6)
            self.paths["gpu_vddgfx_mv"] = (amd + "/in0_input", 1.0)
            self.paths["gpu_vddnb_mv"] = (amd + "/in1_input", 1.0)
            for pf in ("power1_input", "power1_average"):
                if os.path.exists(f"{amd}/{pf}"):
                    self.paths["gpu_power_sw_w"] = (f"{amd}/{pf}", 1e-6)
                    break
        if nct:
            for i in (1, 2, 3):
                self.paths[f"board_t{i}_c"] = (f"{nct}/temp{i}_input", 1e-3)
            for i in range(1, 9):
                p = f"{nct}/fan{i}_input"
                if os.path.exists(p):
                    self.paths[f"fan{i}_rpm"] = (p, 1.0)
            for i in (1, 2):
                self.paths[f"pwm{i}"] = (f"{nct}/pwm{i}", 1.0)
        if nvme:
            self.paths["nvme_c"] = (nvme + "/temp1_input", 1e-3)
        # Watchdog-critical sensors: CPU Tctl and GPU edge must both exist.
        self.critical = [k for k in ("tctl_c", "gpu_edge_c") if k in self.paths]

    def read(self, keys=None):
        out = {}
        for k, (p, scale) in self.paths.items():
            if keys and k not in keys:
                continue
            try:
                out[k] = round(int(_rd(p)) * scale, 3)
            except (OSError, ValueError):
                out[k] = None
        return out

    def od_state(self):
        """Current OD set point from pp_od_clk_voltage (driver-side table)."""
        try:
            txt = _rd(self.card + "/pp_od_clk_voltage")
        except (OSError, TypeError):
            return None, None
        m1 = re.search(r"OD_SCLK:\s*\n\s*0:\s*(\d+)Mhz", txt)
        m2 = re.search(r"OD_VDDC:\s*\n\s*0:\s*(\d+)mV", txt)
        return (int(m1.group(1)) if m1 else None, int(m2.group(1)) if m2 else None)


def cpu_mhz():
    """Per-CPU MHz from /proc/cpuinfo: on x86 APERF/MPERF-based for busy CPUs (TSC-scaled: 3500 MHz reads ~3493.3);
    for idle CPUs the kernel reports a fallback value that does not measure occupancy (review 2026-11-08 C2)."""
    vals = []
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("cpu MHz"):
                    vals.append(float(line.split(":")[1]))
    except OSError:
        pass
    return vals


def now():
    return time.time()


def session_pids(sid):
    """PIDs whose session id is sid (scan /proc). Bench commands start with start_new_session=True, so the runner's
    child pid is the session id of every descendant, including `timeout`, which moves itself into its OWN process
    group: killpg(sid) alone missed it and left memtest_vulkan running after a kill (S57, 2026-11-11)."""
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            st = open(f"/proc/{d}/stat").read()
            fields = st[st.rindex(")") + 2:].split()
            if int(fields[3]) == sid:          # fields after comm: state ppid pgrp session ...
                out.append(int(d))
        except (OSError, ValueError, IndexError):
            continue
    return out


def kill_session(sid, sig):
    """Signal the process group sid and every process of session sid."""
    try:
        os.killpg(sid, sig)
    except (ProcessLookupError, PermissionError):
        pass
    for pid in session_pids(sid):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
