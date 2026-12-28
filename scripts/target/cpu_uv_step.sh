#!/usr/bin/env bash
# Phase 2.4a — one CPU undervolt step at stock clock: apply -> readback under load -> validation -> verdict.
# Run as root, watchdog active, GPU governor STOPPED, collector running:
#   [VCAP=1250] cpu_uv_step.sh SESSION SCALE [FREQ=3500] [TEMP=85]   (FREQ > 3500 passes --oc)
# Validation (~6 min): stress-ng cpu all methods --verify 180 s, stress-ng matrix --verify 60 s,
# 7z b (CRC-checked), STREAM (solution check), kernel log scan (MCE / hardware error / oops / segfault).
# On any failure: restore stock (cpu_smu.py restore) and exit 1. On success the setting is LEFT applied
# (next step starts from it); the caller restores at the end of the descent.
# Review 2026-11-08: thread / active-core counts come from the system (8-core unlock), the readback takes 3
# samples (max VID vs VCAP, min VID vs VMIN), and VMIN (env, mV) = predicted edge + margin set by cpu_oc_map.sh:
# a step whose MEASURED VID is below it fails before any validation load (B1).
set -uo pipefail
S=${1:?session}; SC=${2:?scale}; F=${3:-3500}; TEMP=${4:-85}; VCAP=${VCAP:-1250}; VMIN=${VMIN:-0}
NTH=$(nproc); NACT=${NACT:-$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l)}
OC=""; [ "$F" -gt 3500 ] && OC="--oc"
BASE=/home/user/bc250-atlas; OUT=$BASE/data/raw/$S/uv; TOOLS=/home/user/bc250-tools
RUN=/run/bc250-atlas; SMU="$BASE/scripts/cpu_smu.py $OUT/smu.jsonl"
mkdir -p "$OUT"; TAG="f${F}_s${SC}${TAGSUF:-}"; L=$OUT/$TAG; mkdir -p "$L"   # TAGSUF: repeated validations
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/steps.log"; }
guard() {
  [ -e $RUN/abort.json ] && { log "$TAG ABORT file present"; exit 2; }
  local hb; hb=$(python3 -c "import json;print(int(json.load(open('$RUN/watchdog.hb'))['t_unix']))" 2>/dev/null || echo 0)
  (( $(date +%s) - hb <= 10 )) || { log "$TAG watchdog heartbeat stale"; exit 2; }
}
fail() { log "$TAG FAIL: $*"; pkill -x stress-ng; $SMU restore > "$L/restore.json"; log "$TAG restored stock"; exit 1; }

guard
K0=$(journalctl -k --no-pager -o cat | wc -l)
$SMU apply "$F" "$SC" "$TEMP" $OC > "$L/apply.json" || { log "$TAG apply refused"; exit 3; }
# readback under load: VID and core clocks with all threads busy, 3 samples (6, 9, 12 s);
# readback_load.json = the middle sample (kept for the analysis scripts), readback_load_{1,2,3}.json = all
stress-ng --cpu "$NTH" --cpu-method matrixprod --timeout 16s --quiet & P=$!; sleep 6
for i in 1 2 3; do $SMU status > "$L/readback_load_$i.json"; [ $i -lt 3 ] && sleep 3; done; wait $P
cp "$L/readback_load_2.json" "$L/readback_load.json"
read -r VHI VLO CLK < <(python3 -c "
import json; d=[json.load(open('$L/readback_load_%d.json' % i))['before'] for i in (1,2,3)]
v=[x['cpu_vid_mv'] for x in d]; print(max(v), min(v), min(sorted(x['core_mhz'])[-$NACT] for x in d))")
log "$TAG readback vid $VLO-$VHI mV (3 samples) min active-core clock $CLK MHz ($NACT cores) cores $(python3 -c "import json;print(json.load(open('$L/readback_load.json'))['before']['core_mhz'])")"
(( VHI > VCAP )) && fail "measured VID $VHI mV > cap $VCAP mV"
(( VLO < VMIN )) && fail "measured VID $VLO mV < predicted edge + margin $VMIN mV (bounded mode)"
(( CLK < F - 50 )) && fail "active core clock $CLK MHz < target $F - 50 (throttling / not reached)"

guard; stress-ng --cpu "$NTH" --cpu-method all --verify --timeout 180s --metrics-brief > "$L/cpu_all.txt" 2>&1 \
  || fail "stress-ng cpu all rc=$?"
guard; stress-ng --matrix "$NTH" --verify --timeout 60s --metrics-brief > "$L/matrix.txt" 2>&1 \
  || fail "stress-ng matrix rc=$?"
guard; $TOOLS/bin/7zz b -mmt"$NTH" > "$L/7z.txt" 2>&1 || fail "7z rc=$?"
grep -qi "error" "$L/7z.txt" && fail "7z reported error"
guard; OMP_NUM_THREADS="$NACT" OMP_PROC_BIND=spread $TOOLS/bin/stream > "$L/stream.txt" 2>&1 || fail "stream rc=$?"
grep -q "Solution Validates" "$L/stream.txt" || fail "stream validation"
journalctl -k --no-pager -o cat | tail -n +$((K0 + 1)) > "$L/kmsg.txt"
grep -Eiq "mce|hardware error|machine check|oops|segfault|general protection|BUG:" "$L/kmsg.txt" && fail "kernel log"
log "$TAG PASS (7z $(awk '/^Tot:/{print $NF}' "$L/7z.txt") MIPS)"
