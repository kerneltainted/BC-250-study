#!/usr/bin/env bash
# Lab-side control of the BC-250 atlas harness.
#   remote.sh deploy                  copy scripts/target to the target
#   remote.sh wd-start | wd-stop | wd-status | wd-clear
#   remote.sh col-start SESSION | col-stop
#   remote.sh run PLAN_JSON SESSION   (starts watchdog+collector if needed, runner as systemd unit)
#   remote.sh status SESSION
#   remote.sh pull SESSION            rsync target data/raw/SESSION -> data/raw/SESSION
# sudo password: read from $BC250_SUDO_PASS (never stored in the repo).
set -euo pipefail
HOST=${BC250_HOST:-bc250}
USERN=${BC250_USER:-user}
RBASE=/home/$USERN/bc250-atlas
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=8 "$USERN@$HOST")

rsudo() { : "${BC250_SUDO_PASS:?set BC250_SUDO_PASS}"; printf '%s\n' "$BC250_SUDO_PASS" | "${SSH[@]}" "sudo -S -p '' $*"; }

cmd=${1:-}; shift || true
case $cmd in
deploy)
  "${SSH[@]}" "mkdir -p $RBASE/scripts $RBASE/data/raw $RBASE/plans"
  scp -q "$ROOT"/scripts/target/*.py "$ROOT"/scripts/target/trace_21d.sh "$ROOT"/scripts/target/cpu_uv_step.sh "$ROOT"/scripts/target/cpu_oc_map.sh "$ROOT"/scripts/target/cpu_oc_session.sh "$ROOT"/scripts/target/cpu_prequal.sh "$ROOT"/scripts/target/cpu_core_verify.sh "$ROOT"/scripts/target/cpu_thermal_probe.sh "$ROOT"/scripts/target/profile.sh "$ROOT"/scripts/target/cpu_core_oc_test.sh "$ROOT"/scripts/target/furmark_test.sh "$ROOT"/scripts/target/furmark_combo_test.sh "$ROOT"/scripts/target/snap_state.sh "$USERN@$HOST:$RBASE/scripts/"
  echo deployed ;;
wd-start)
  if rsudo systemctl is-active --quiet bc250-watchdog; then echo "watchdog already active"; else
    rsudo systemd-run --unit=bc250-watchdog --property=Restart=always --property=RestartSec=1 \
      ${BC250_WD_THRESHOLD_C:+--setenv=BC250_WD_THRESHOLD_C=$BC250_WD_THRESHOLD_C} \
      ${BC250_WD_SUPERVISED:+--setenv=BC250_WD_SUPERVISED=$BC250_WD_SUPERVISED} \
      /usr/bin/python3 -I $RBASE/scripts/watchdog.py
    sleep 2; rsudo systemctl is-active bc250-watchdog; fi ;;
wd-stop)   rsudo systemctl stop bc250-watchdog; rsudo systemctl reset-failed bc250-watchdog 2>/dev/null || true ;;
wd-status) rsudo "sh -c 'systemctl is-active bc250-watchdog; cat /run/bc250-atlas/watchdog.hb; echo; ls /run/bc250-atlas; tail -5 /run/bc250-atlas/watchdog.log; cat /run/bc250-atlas/abort.json 2>/dev/null'" ;;
wd-clear)  rsudo /usr/bin/python3 -I $RBASE/scripts/watchdog.py --clear ;;
col-start)
  S=${1:?session}
  "${SSH[@]}" "mkdir -p $RBASE/data/raw/$S"
  rsudo systemctl is-active --quiet bc250-collector && rsudo systemctl stop bc250-collector || true
  rsudo systemctl reset-failed bc250-collector 2>/dev/null || true
  rsudo systemd-run --unit=bc250-collector /usr/bin/python3 -I $RBASE/scripts/collector.py $RBASE/data/raw/$S/timeseries.csv
  echo "collector -> $S" ;;
col-stop)  rsudo systemctl stop bc250-collector || true ;;
run)
  PLAN=${1:?plan}; S=${2:?session}
  scp -q "$PLAN" "$USERN@$HOST:$RBASE/plans/$S.json"
  "$0" wd-start
  "$0" col-start "$S"
  rsudo "sh -c '[ -s $RBASE/data/raw/$S/env.json ] || /usr/bin/python3 -I $RBASE/scripts/env_collect.py > $RBASE/data/raw/$S/env.json'"
  rsudo systemctl reset-failed bc250-runner 2>/dev/null || true
  rsudo systemd-run --unit=bc250-runner --property=MemoryMax=12G \
    /usr/bin/python3 -I $RBASE/scripts/runner.py $RBASE/plans/$S.json $RBASE/data/raw/$S
  echo "runner started for $S" ;;
status)
  S=${1:?session}
  "${SSH[@]}" "cat $RBASE/data/raw/$S/runner_status.json 2>/dev/null; echo; tail -4 $RBASE/data/raw/$S/runner.log 2>/dev/null; tail -1 $RBASE/data/raw/$S/timeseries.csv"
  # no sudo here: an empty password piped to sudo counts as a faillock failure (2026-11-15)
  "${SSH[@]}" "systemctl is-active bc250-runner bc250-watchdog bc250-collector; cat /run/bc250-atlas/abort.json 2>/dev/null; true" ;;
pull)
  S=${1:?session}
  mkdir -p "$ROOT/data/raw/$S"
  # data/raw is immutable on the lab side: rsync never deletes or overwrites newer local files.
  rsync -a --update -e "ssh -o BatchMode=yes" "$USERN@$HOST:$RBASE/data/raw/$S/" "$ROOT/data/raw/$S/" 2>/dev/null \
    || scp -rq "$USERN@$HOST:$RBASE/data/raw/$S/." "$ROOT/data/raw/$S/"
  echo "pulled $S" ;;
*) sed -n '2,10p' "$0"; exit 2 ;;
esac
