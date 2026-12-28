#!/usr/bin/env bash
# Lab-side orchestrator for a boot A/B/A experiment (2026-11-06).
# Usage: boot_aba.sh A1_SESSION ENTRY B_SESSION B_PLAN B_TOKEN A2_SESSION A2_PLAN
#   1. wait for A1 (already running/chained on the target) to finish cleanly; pull it
#   2. bootctl set-oneshot ENTRY; reboot; check /proc/cmdline contains B_TOKEN; wd-start; run B
#   3. wait for B; pull; reboot (one-shot consumed -> default entry); check B_TOKEN absent; run A2
#   4. wait for A2; pull.
# Never changes the default boot entry. On any failure after the B boot it reboots once more
# to return to the default entry, then stops.
set -uo pipefail
A1=$1 ENTRY=$2 B=$3 BPLAN=$4 TOKEN=$5 A2=$6 A2PLAN=$7
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
R="$ROOT/scripts/lab/remote.sh"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=8 user@${BC250_HOST:-bc250})
RAW=/home/user/bc250-atlas/data/raw
: "${BC250_SUDO_PASS:?}"
log() { echo "$(date -Is) $*"; }
rsudo() { printf '%s\n' "$BC250_SUDO_PASS" | "${SSH[@]}" "sudo -S -p '' $*"; }

wait_session() {  # 0 = finished clean, 1 = aborted/died
  local S=$1 st
  while true; do
    sleep 120
    # "active" if the runner or a chain unit (cool-down before the next session) is running
    st=$("${SSH[@]}" "cat $RAW/$S/runner_status.json 2>/dev/null; echo; systemctl is-active bc250-runner 'bc250-chain-*' | grep -m1 '^active' || echo inactive; ls /run/bc250-atlas/abort.json 2>/dev/null; true" 2>/dev/null) || continue   # `; true`: ls fails when all is fine
    if grep -q '"finished": true' <<<"$st"; then
      grep -q '"aborted": true' <<<"$st" && { log "$S finished WITH ABORT"; return 1; }
      grep -q abort.json <<<"$st" && { log "$S finished but abort latched"; return 1; }
      log "$S finished clean"; return 0
    fi
    grep -q '^active' <<<"$st" || { sleep 60; "${SSH[@]}" "grep -q '\"finished\": true' $RAW/$S/runner_status.json" 2>/dev/null && continue; log "$S runner not active and not finished"; return 1; }
  done
}

reboot_target() {  # $1 = oneshot entry or "" ; waits for a new boot_id
  local old new i
  old=$("${SSH[@]}" cat /proc/sys/kernel/random/boot_id)
  [ -n "$1" ] && { rsudo bootctl set-oneshot "$1" || return 1; rsudo "sh -c 'bootctl status 2>/dev/null | grep -i oneshot'"; }
  rsudo systemctl stop bc250-collector bc250-watchdog 2>/dev/null
  log "reboot (oneshot='${1}')"
  rsudo systemd-run --on-active=3 /usr/bin/systemctl reboot >/dev/null
  for i in $(seq 1 90); do
    sleep 10
    new=$("${SSH[@]}" cat /proc/sys/kernel/random/boot_id 2>/dev/null) || continue
    [ -n "$new" ] && [ "$new" != "$old" ] && { log "target back up after ~$((i*10)) s"; sleep 120; return 0; }
  done
  log "target did not come back within 15 min"; return 1
}

start_session() {  # $1 session, $2 plan, $3 want token present (1/0)
  local cl
  cl=$("${SSH[@]}" cat /proc/cmdline)
  log "cmdline: $cl"
  if [ "$3" = 1 ]; then grep -q -- "$TOKEN" <<<"$cl" || { log "token missing"; return 1; }
  else grep -q -- "$TOKEN" <<<"$cl" && { log "token unexpectedly present"; return 1; }; fi
  "${SSH[@]}" "systemctl is-active cyan-skillfish-governor-smu tuned bc250-smu-oc bc250-cu-live-manager; grep . /sys/devices/system/cpu/vulnerabilities/{spectre_v2,retbleed,spec_rstack_overflow}" | sed 's/^/  /'
  "$R" deploy >/dev/null
  "$R" run "$2" "$1" | tail -2
}

log "waiting for $A1"
wait_session "$A1" || { log "stop: $A1 not clean, nothing rebooted"; exit 1; }
"$R" wd-status >/dev/null 2>&1; "$R" pull "$A1"; "$R" pull S15-F2d-preempt
reboot_target "$ENTRY" || exit 1
if ! start_session "$B" "$BPLAN" 1 || ! wait_session "$B"; then
  "$R" pull "$B"; log "B failed -> reboot to default and stop"; reboot_target ""; "$R" wd-start; exit 1
fi
"$R" pull "$B"
reboot_target "" || exit 1
start_session "$A2" "$A2PLAN" 0 || { "$R" wd-start; exit 1; }
wait_session "$A2"; rc=$?
"$R" pull "$A2"
log "ABA done rc=$rc"
exit $rc
