#!/usr/bin/env python3
"""Read-only environment snapshot of the BC-250 -> JSON on stdout.

Run as root (dmidecode, debugfs-free). No personal data: no hostname, IP, MAC,
serials, machine-id, PARTUUID. Never writes to sysfs/SMU/registers.
"""
import glob
import hashlib
import json
import os
import platform
import re
import subprocess
import time


def sh(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def rd(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {type(e).__name__}"


def sha256(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:  # noqa: BLE001
        return None


def redact(s):
    s = re.sub(r"PARTUUID=[0-9a-fA-F-]+", "PARTUUID=<redacted>", s)
    s = re.sub(r"UUID=[0-9a-fA-F-]+", "UUID=<redacted>", s)
    return s


def drm_card():
    for c in sorted(glob.glob("/sys/class/drm/card[0-9]")):
        if os.path.exists(c + "/device/pp_od_clk_voltage") or "amdgpu" in os.path.realpath(c + "/device/driver"):
            return c + "/device"
    return None


def hwmon():
    out = {}
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        name = rd(h + "/name")
        chans = {}
        for f in sorted(glob.glob(h + "/*_input")):
            ch = os.path.basename(f)[:-6]
            chans[ch] = {"label": rd(f"{h}/{ch}_label") if os.path.exists(f"{h}/{ch}_label") else None}
        out[f"{name}@{os.path.basename(h)}"] = chans
    return out


PKGS = ("linux linux-headers linux-cachyos-bc250 mesa vulkan-radeon libdrm linux-firmware "
        "stress-ng rt-tests perf tuned glmark2 vkmark vulkan-tools clinfo bpftrace bcc-libbpf-tools "
        "umr python gcc glibc systemd")

SERVICES = ["cyan-skillfish-governor-smu", "bc250-smu-oc", "bc250-cu-live-manager",
            "bc250-memory-setup", "tuned", "irqbalance", "power-profiles-daemon",
            "systemd-timesyncd", "NetworkManager", "sshd", "display-manager"]

CONFIGS = ["/etc/cyan-skillfish-governor-smu/config.toml", "/etc/bc250-smu-oc.conf",
           "/etc/bc250-cu-live-manager.conf", "/etc/tuned/active_profile",
           "/etc/tuned/profiles/bc250-rt-latency/tuned.conf"]


def main():
    card = drm_card()
    cpu = "/sys/devices/system/cpu"
    env = {
        "schema": "bc250-env/1",
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": {
            "pretty_name": sh(". /etc/os-release; echo $PRETTY_NAME"),
            "kernel": platform.release(),
            "kernel_version": rd("/proc/version").split(" (")[0],
            "cmdline": redact(rd("/proc/cmdline")),
            "preempt": sh("uname -v"),
            "realtime": rd("/sys/kernel/realtime") if os.path.exists("/sys/kernel/realtime") else "absent",
            "default_target": sh("systemctl get-default"),
            "graphical_sessions": len([l for l in sh("loginctl list-sessions --no-legend").splitlines()
                                       if "seat0" in l]),
            # review 10/11 B1: X session type matters for glmark2/vkmark (greeter-only vs logged-in desktop)
            "seat0_sessions": [sh(f"loginctl show-session {l.split()[0]} -p Class -p Type -p Desktop --value | tr '\\n' ' '")
                               for l in sh("loginctl list-sessions --no-legend").splitlines() if "seat0" in l],
        },
        "packages": dict(l.split(" ", 1) for l in sh(f"pacman -Q {PKGS} 2>/dev/null").splitlines() if " " in l),
        "firmware": {
            "bios_vendor": sh("dmidecode -s bios-vendor"),
            "bios_version": sh("dmidecode -s bios-version"),
            "bios_date": sh("dmidecode -s bios-release-date"),
            "board_vendor": sh("dmidecode -s baseboard-manufacturer"),
            "board_product": sh("dmidecode -s baseboard-product-name"),
            "cpu_microcode": sh("grep -m1 microcode /proc/cpuinfo | awk '{print $3}'"),
            "memory_configured_speed": sh("dmidecode -t memory | grep -m1 'Configured Memory Speed' | cut -d: -f2"),
        },
        "cpu": {
            "model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"),
            "online": rd(f"{cpu}/online"),
            "present": rd(f"{cpu}/present"),
            "logical": os.cpu_count(),
            "cores": len(set(rd(p) for p in glob.glob(f"{cpu}/cpu*/topology/core_cpus_list"))),
            "smt_control": rd(f"{cpu}/smt/control"),
            "cpufreq_driver": rd(f"{cpu}/cpufreq/policy0/scaling_driver"),
            "governors": sorted(set(rd(p) for p in glob.glob(f"{cpu}/cpufreq/policy*/scaling_governor"))),
            "cpufreq_policies": len(glob.glob(f"{cpu}/cpufreq/policy*")),
            "scaling_max_khz": rd(f"{cpu}/cpufreq/policy0/scaling_max_freq"),
            "boost": rd(f"{cpu}/cpufreq/boost") if os.path.exists(f"{cpu}/cpufreq/boost") else "absent",
            "cpuidle_driver": rd(f"{cpu}/cpuidle/current_driver"),
            "cpuidle_states": [rd(p) for p in sorted(glob.glob(f"{cpu}/cpu0/cpuidle/state*/name"))],
            "cpuidle_governor": rd(f"{cpu}/cpuidle/current_governor"),
            # per-state "name:latency_us:disabled_cpus" over all CPUs (C-state off experiments)
            "cpuidle_detail": [f"{rd(d + '/name')}:{rd(d + '/latency')}:"
                               f"{sum(rd(p) == '1' for p in glob.glob(cpu + '/cpu[0-9]*/cpuidle/' + os.path.basename(d) + '/disable'))}"
                               for d in sorted(glob.glob(f"{cpu}/cpu0/cpuidle/state*"))],
            "scaling_min_khz": rd(f"{cpu}/cpufreq/policy0/scaling_min_freq"),
            "vulnerabilities": {os.path.basename(p): rd(p) for p in sorted(glob.glob(f"{cpu}/vulnerabilities/*"))},
        },
        "memory": {
            "memtotal_kib": int(sh("awk '/MemTotal/{print $2}' /proc/meminfo") or 0),
            "swap": sh("swapon --show --noheadings") or "none",
            "thp_enabled": rd("/sys/kernel/mm/transparent_hugepage/enabled"),
            "thp_defrag": rd("/sys/kernel/mm/transparent_hugepage/defrag"),
            "swappiness": rd("/proc/sys/vm/swappiness"),
            "ttm_pages_limit": rd("/sys/module/ttm/parameters/pages_limit"),
            "zswap_enabled": rd("/sys/module/zswap/parameters/enabled"),
        },
        "gpu": {},
        "sysctl": {k: rd("/proc/sys/" + k.replace(".", "/")) for k in
                   ["kernel.nmi_watchdog", "kernel.timer_migration", "kernel.sched_rt_runtime_us",
                    "kernel.sched_autogroup_enabled", "kernel.perf_event_paranoid",
                    "kernel.panic", "kernel.panic_on_oops", "kernel.hardlockup_panic", "kernel.softlockup_panic"]},
        # runtime recovery protections (review 2026-11-08 B3): systemd hardware watchdog + watchdog0 state
        "hw_watchdog": {"systemd_RuntimeWatchdogUSec": sh("systemctl show -p RuntimeWatchdogUSec --value"),
                        **{k: rd(f"/sys/class/watchdog/watchdog0/{k}") for k in
                           ("identity", "state", "timeout", "timeleft", "bootstatus", "nowayout")}},
        "last_reset_reason": sh("journalctl -b -k --no-pager -o cat | grep -m2 'Previous system reset reason'"),
        # background daemons that can add noise (review 2026-11-08 M9)
        "background_daemons": sh("ps -eo comm= | grep -E '^(pmda|pmcd|pmlogger|tuned|irqbalance|smartd)' | sort | uniq -c"),
        "pm_qos_cpu_dma_latency_us": None,
        "services": {s: {"active": sh(f"systemctl is-active {s}"), "enabled": sh(f"systemctl is-enabled {s}")}
                     for s in SERVICES},
        "user_services": {"bc250-control-centerd": sh(
            "runuser -u user -- env XDG_RUNTIME_DIR=/run/user/1000 systemctl --user is-active bc250-control-centerd")},
        "control_center_version": rd("/home/user/.local/share/bc250-control-center/VERSION"),
        "tuned_profile": rd("/etc/tuned/active_profile"),
        "configs": {p: {"sha256": sha256(p), "content": rd(p) if os.path.exists(p) else None} for p in CONFIGS},
        "hwmon": hwmon(),
        "vulkan": sh("vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverInfo|apiVersion|conformanceVersion' | sort -u"),
        "opencl_platforms": sh("clinfo -l 2>&1 | head -5"),
        "notes": [
            "Read-only snapshot; no SMU/register access.",
            "Kernel differs from campaign pin 7.2.4: record as the campaign kernel from 2026-11-04.",
        ],
    }
    try:
        import struct
        with open("/dev/cpu_dma_latency", "rb", buffering=0) as f:
            env["pm_qos_cpu_dma_latency_us"] = struct.unpack("i", f.read(4))[0]
    except Exception as e:  # noqa: BLE001
        env["pm_qos_cpu_dma_latency_us"] = f"ERROR: {e}"
    # cache topology (review C1): L3 sharing per CPU -> CCX map, SMT siblings
    topo = {}
    for c in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*"), key=lambda p: int(p.rsplit("cpu", 1)[1])):
        topo[os.path.basename(c)] = {"l3_shared": rd(c + "/cache/index3/shared_cpu_list"),
                                     "smt_siblings": rd(c + "/topology/thread_siblings_list")}
    env["cpu_topology"] = topo
    if card:
        g = env["gpu"]
        g["pci_id"] = rd(card + "/vendor") + ":" + rd(card + "/device")
        g["revision"] = rd(card + "/revision")
        for f in ["mem_info_vram_total", "mem_info_vis_vram_total", "mem_info_gtt_total"]:
            v = rd(f"{card}/{f}")
            g[f + "_mib"] = round(int(v) / 2**20, 2) if v.isdigit() else v
        g["power_dpm_force_performance_level"] = rd(card + "/power_dpm_force_performance_level")
        g["pp_od_clk_voltage"] = rd(card + "/pp_od_clk_voltage")
        g["current_link"] = rd(card + "/current_link_speed") + " x" + rd(card + "/current_link_width")
        g["amdgpu_params"] = {os.path.basename(p): rd(p) for p in sorted(glob.glob("/sys/module/amdgpu/parameters/*"))
                              if os.path.basename(p) in ("ppfeaturemask", "sg_display", "runpm", "gpu_recovery",
                                                         "dpm", "aspm", "vm_fragment_size", "gttsize", "lockup_timeout",
                                                         "dcdebugmask", "noretry", "mes")}
        g["cu_info_kernel_log"] = sh("journalctl -b -k --no-pager | grep -m1 -oE 'SE [0-9]+, SH per SE [0-9]+, CU per SH [0-9]+, active_cu_number [0-9]+'")
    print(json.dumps(env, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
