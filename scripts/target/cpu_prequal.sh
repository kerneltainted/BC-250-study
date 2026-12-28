#!/usr/bin/env bash
# Phase 2.4 — pre-qualification of a CPU operating point before an n=10 measurement (review 2026-11-08 §6.2).
# Run as root via systemd-run, watchdog active, GPU governor STOPPED, collector running, OPERATOR PRESENT:
#   [VCAP=1250] [VMIN=mV] cpu_prequal.sh SESSION FREQ SCALE [TEMP=75]
# 1) three full validations (cpu_uv_step.sh, each one re-applies the setting: apply -> 3-sample readback ->
#    stress-ng cpu all --verify 180 s, matrix --verify 60 s, 7z b, STREAM, kernel log);
# 2) ~30 min mixed soak at the same setting, every segment with --verify where available:
#    all-core cpu all / matrix; load steps 30/60/100 %; one thread pinned to each physical core in turn;
#    idle <-> load cycles (di/dt transitions); 7z b loop; effective clock per CPU (perf cycles / task-clock).
# Any failure: restore stock, exit 1. Success: restore stock, exit 0. GPU governor restarted by the caller.
set -uo pipefail
S=${1:?session}; F=${2:?freq}; SC=${3:?scale}; TEMP=${4:-75}
export VCAP=${VCAP:-1250} VMIN=${VMIN:-0}
OC=""; [ "$F" -gt 3500 ] && OC="--oc"
BASE=/home/user/bc250-atlas; OUT=$BASE/data/raw/$S/uv; TOOLS=/home/user/bc250-tools; RUN=/run/bc250-atlas
SMU="$BASE/scripts/cpu_smu.py $OUT/smu.jsonl"; mkdir -p "$OUT"; L=$OUT/soak_f${F}_s${SC}; mkdir -p "$L"
NTH=$(nproc)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/steps.log"; }
guard() {
  [ -e $RUN/abort.json ] && { log "prequal ABORT file present"; $SMU restore > "$L/restore.json"; exit 2; }
  local hb; hb=$(python3 -c "import json;print(int(json.load(open('$RUN/watchdog.hb'))['t_unix']))" 2>/dev/null || echo 0)
  (( $(date +%s) - hb <= 10 )) || { log "prequal watchdog heartbeat stale"; $SMU restore > "$L/restore.json"; exit 2; }
}
fail() { log "soak_f${F}_s${SC} FAIL: $*"; pkill -x stress-ng; pkill -x 7zz; $SMU restore > "$L/restore.json"; log "restored stock"; exit 1; }
seg() {  # seg NAME CMD...: run one soak segment, fail on non-zero rc
  local n=$1; shift; guard; log "soak segment $n start"
  "$@" > "$L/$n.txt" 2>&1 || fail "segment $n rc=$?"
}

log "prequal start f$F s$SC TEMP=$TEMP VCAP=$VCAP VMIN=$VMIN nproc=$NTH"
for r in 1 2 3; do
  TAGSUF="_v$r" $BASE/scripts/cpu_uv_step.sh "$S" "$SC" "$F" "$TEMP"; rc=$?
  [ $rc -eq 0 ] || { log "prequal: validation $r failed rc=$rc (stock restored by the step)"; exit 1; }
  sleep 20
done
log "prequal: 3/3 validations passed, mixed soak (setting still applied)"
K0=$(journalctl -k --no-pager -o cat | wc -l)
# physical cores: first logical CPU of each core id
CORES=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, '!seen[$2]++{print $1}')

seg cpu_all stress-ng --cpu "$NTH" --cpu-method all --verify --timeout 300s --metrics-brief
seg matrix stress-ng --matrix "$NTH" --verify --timeout 180s --metrics-brief
for ld in 30 60 100; do
  seg load$ld stress-ng --cpu "$NTH" --cpu-method all --cpu-load "$ld" --verify --timeout 120s --metrics-brief
done
for c in $CORES; do
  seg pin_cpu$c taskset -c "$c" stress-ng --cpu 1 --cpu-method all --verify --timeout 30s --metrics-brief
done
for i in $(seq 1 10); do
  sleep 20; seg cycle$i stress-ng --cpu "$NTH" --cpu-method matrixprod --verify --timeout 20s --metrics-brief
done
for i in 1 2 3; do
  seg 7z_$i $TOOLS/bin/7zz b -mmt"$NTH"
  grep -qi "error" "$L/7z_$i.txt" && fail "7z_$i reported error"
done
# effective clock per CPU under an all-core load: cycles / task-clock (ref-cycles unavailable on this PMU)
guard
perf stat -a -A -x, -e cycles,task-clock -o "$L/perf_clock.csv" -- \
  stress-ng --cpu "$NTH" --cpu-method matrixprod --verify --timeout 20s --metrics-brief > "$L/perf_load.txt" 2>&1 \
  || fail "perf clock segment rc=$?"
journalctl -k --no-pager -o cat | tail -n +$((K0 + 1)) > "$L/kmsg.txt"
grep -Eiq "mce|hardware error|machine check|oops|segfault|general protection|BUG:" "$L/kmsg.txt" && fail "kernel log"
$SMU restore > "$L/restore.json"
log "prequal f$F s$SC PASS (3 validations + mixed soak), stock restored"
