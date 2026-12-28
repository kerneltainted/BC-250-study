#!/usr/bin/env bash
# Phase 2.5 — 8-core unlock runbook (run from the control node). ONLY with the operator present and confirmed.
#   unlock_8c.sh pre  SESSION   : stop GPU governor, read-only mask dump, verify upstream sha256, write mask (Q3 0x98,
#                                 upstream bc250-unlock-cores.py -f: mask 0xB7 approved by the user as exception
#                                 to CLAUDE.md rule 9, 2026-11-05), read-back, warm reboot (default entry).
#   unlock_8c.sh post SESSION   : after boot: watchdog, runtime protections, GPU governor stopped, mask/topology
#                                 checks (16 CPUs online, cpufreq + cpuidle on every CPU), env.json, then launches
#                                 cpu_core_verify.sh (per-core verification at STOCK SMU settings) as bc250-coreverify.
# Rollback: a cold power cycle restores the factory mask (6c/12t).
# Needs BC250_SUDO_PASS in the environment (never in a file).
set -euo pipefail
MODE=${1:?pre|post}; S=${2:?session}
HOST=${BC250_HOST:-bc250}; U=${BC250_USER:-user}
: "${BC250_SUDO_PASS:?set BC250_SUDO_PASS}"
RB=/home/$U/bc250-atlas; OUT=$RB/data/raw/$S
UP=/home/$U/.local/share/bc250-control-center/ResourceTools/bc250-core-unlock/bc250-unlock-cores.py
SHA=b52bdcc14012c9dd222ebc71b4df11c3e976824a129f01f026bcc38c5482ccc5
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
sr() { printf '%s\n' "$BC250_SUDO_PASS" | ssh "$U@$HOST" "sudo -S -p '' sh -c '$1'"; }
log() { echo "$(date -u +%FT%TZ) $*"; }

case $MODE in
pre)
  ssh "$U@$HOST" "mkdir -p $OUT; systemctl is-active -q bc250-runner && echo RUNNER_ACTIVE || true" | grep -q RUNNER_ACTIVE \
    && { log "runner active: abort"; exit 1; }
  [ "$(ssh "$U@$HOST" "sha256sum $UP | cut -d' ' -f1")" = "$SHA" ] || { log "upstream sha256 mismatch: abort"; exit 1; }
  sr "systemctl stop cyan-skillfish-governor-smu; sleep 2; systemctl is-active cyan-skillfish-governor-smu; true"
  sr "python3 $RB/scripts/core_mask_read.py > $OUT/mask_before.json; nproc > $OUT/nproc_before.txt; lscpu > $OUT/lscpu_before.txt"
  ssh "$U@$HOST" "cat $OUT/mask_before.json"
  sr "cd $OUT && python3 $UP -f 2>&1 | tee $OUT/unlock_write.txt"
  ssh "$U@$HOST" "grep -q 'after write *: 0x......FF' $OUT/unlock_write.txt" || { log "mask write not confirmed: NOT rebooting"; exit 1; }
  sr "python3 $RB/scripts/core_mask_read.py > $OUT/mask_after_write.json"
  ssh "$U@$HOST" "cat $OUT/mask_after_write.json; bootctl status 2>/dev/null | grep -i 'default\|current' | head -3; true"
  log "mask written, warm reboot (default entry) in 3 s"
  sr "systemd-run --on-active=3 systemctl reboot"
  ;;
post)
  for i in $(seq 1 60); do ssh -o ConnectTimeout=5 -o BatchMode=yes "$U@$HOST" true 2>/dev/null && break; sleep 10; done
  ssh "$U@$HOST" "uptime; uname -r; cat /proc/cmdline"
  "$ROOT/scripts/lab/remote.sh" deploy
  "$ROOT/scripts/lab/remote.sh" wd-start
  sr "sysctl -q kernel.panic=10 kernel.panic_on_oops=1 kernel.hardlockup_panic=1 kernel.softlockup_panic=1; busctl set-property org.freedesktop.systemd1 /org/freedesktop/systemd1 org.freedesktop.systemd1.Manager RuntimeWatchdogUSec t 60000000; systemctl stop cyan-skillfish-governor-smu; sleep 2; systemctl is-active cyan-skillfish-governor-smu; true"
  # RCA 2026-11-13: flush the journal every second (runtime only), so kernel messages survive a SoC lock-up
  sr "mkdir -p /run/systemd/journald.conf.d; printf \"[Journal]\\nSyncIntervalSec=1s\\n\" > /run/systemd/journald.conf.d/bc250-sync.conf; systemctl restart systemd-journald"
  sr "mkdir -p $OUT && python3 $RB/scripts/core_mask_read.py > $OUT/mask_after_boot.json; lscpu > $OUT/lscpu_after.txt; journalctl -k -b --no-pager -o cat | grep -Ei \"smpboot|mce|machine check|hardware error|x86/amd|Brought up\" > $OUT/kmsg_boot.txt; true"
  ssh "$U@$HOST" "cat $OUT/mask_after_boot.json; nproc; grep -c . $OUT/kmsg_boot.txt; grep -Ei 'mce|machine check|hardware error' $OUT/kmsg_boot.txt; true"
  N=$(ssh "$U@$HOST" nproc)
  [ "$N" -eq 16 ] || { log "nproc=$N (expected 16): unlock not effective, stop"; exit 1; }
  MISS=$(ssh "$U@$HOST" 'for c in /sys/devices/system/cpu/cpu[0-9]*; do [ -d $c/cpufreq ] && [ -d $c/cpuidle ] || echo ${c##*/}; done')
  [ -z "$MISS" ] || { log "CPUs without cpufreq/cpuidle: $MISS — stop (4/11 anomaly on CPUs 12-15)"; exit 1; }
  sr "/usr/bin/python3 -I $RB/scripts/env_collect.py > $OUT/env.json; true"
  "$ROOT/scripts/lab/remote.sh" col-start "$S"
  sr "systemd-run --unit=bc250-coreverify --collect /usr/bin/bash $RB/scripts/cpu_core_verify.sh $S 120"
  log "cpu_core_verify.sh running (unit bc250-coreverify), ~8 x 3.7 min + ~8 min all-core"
  ;;
*) echo "usage: $0 pre|post SESSION"; exit 2 ;;
esac
