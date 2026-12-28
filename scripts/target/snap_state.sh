#!/usr/bin/env bash
# snap.sh OUT TAG : read-only state snapshot (persistence check across a cold boot)
O=$1; T=$2; mkdir -p $O; B=/home/user/bc250-atlas
{
echo "== uptime"; uptime; echo "== cmdline"; sed -E "s/PARTUUID=[0-9a-f-]+/PARTUUID=<redacted>/" /proc/cmdline; echo "== nproc"; nproc
echo "== bootctl"; bootctl status 2>/dev/null | grep -iE 'current entry|default entry|oneshot' 
echo "== governor"; systemctl is-active cyan-skillfish-governor-smu; systemctl is-enabled cyan-skillfish-governor-smu
echo "== pp_od_clk_voltage"; cat /sys/class/drm/card*/device/pp_od_clk_voltage 2>/dev/null
echo "== power_dpm_force_performance_level"; cat /sys/class/drm/card*/device/power_dpm_force_performance_level 2>/dev/null
echo "== cpufreq"; for f in scaling_governor scaling_max_freq cpuinfo_max_freq; do echo "$f: $(cat /sys/devices/system/cpu/cpu*/cpufreq/$f 2>/dev/null | sort | uniq -c | tr '\n' ' ')"; done
echo "== cpuidle cpus"; ls -d /sys/devices/system/cpu/cpu*/cpuidle 2>/dev/null | wc -l
echo "== mask"; python3 $B/scripts/core_mask_read.py 2>&1
echo "== sysctl"; sysctl kernel.panic kernel.hardlockup_panic kernel.softlockup_panic 2>/dev/null
echo "== services"; systemctl is-active bc250-watchdog bc250-collector bc250-runner
} > $O/state_$T.txt 2>&1
python3 $B/scripts/env_collect.py > $O/env_$T.json 2>/dev/null
chown -R user:user $O
