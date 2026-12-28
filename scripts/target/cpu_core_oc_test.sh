#!/usr/bin/env bash
# Per-core test of the 8c overclock edge (review 2026-11-11: is the corrected MCE at 3800 MHz / scale -35 a property
# of core 3 or of the 8-core load?). OPERATOR PRESENT ONLY. Run as root, watchdog active, GPU governor STOPPED,
# collector running:
#   cpu_core_oc_test.sh SESSION FREQ SCALE CPUS TAG [SECONDS=300]
# CPUS = taskset list for the load (e.g. 6,7 = core 3; 0-5,8-15 = all cores except core 3; 0-15 = all).
# All cores run at FREQ (the SMU sets one all-core clock); only CPUS are loaded. Steps:
#   apply (cpu_smu.py, --oc above 3500) -> readback under the load (3 samples) -> stress-ng cpu all --verify on CPUS
#   for SECONDS -> kernel log scan (MCE / hardware error / oops) -> restore stock (always).
# A corrected MCE also trips the independent watchdog (kernel_message abort), which restores stock on its own.
# Output: data/raw/SESSION/coreoc/TAG/ (apply.json, readback_load_*.json, stress.log, kmsg.txt, verdict.txt).
set -uo pipefail
S=${1:?session}; F=${2:?freq}; SC=${3:?scale}; CPUS=${4:?cpus}; TAG=${5:?tag}; T=${6:-300}
VCAP=${VCAP:-1150}
OC=""; [ "$F" -gt 3500 ] && OC="--oc"
BASE=/home/user/bc250-atlas; OUT=$BASE/data/raw/$S/coreoc; L=$OUT/$TAG; RUN=/run/bc250-atlas
SMU="$BASE/scripts/cpu_smu.py $OUT/smu.jsonl"
mkdir -p "$L"
NLOAD=$(taskset -c "$CPUS" nproc)
log() { echo "$(date -u +%FT%TZ) $TAG $*" | tee -a "$OUT/steps.log"; }
verdict() { echo "$1" > "$L/verdict.txt"; log "$1"; }
guard() {
  [ -e $RUN/abort.json ] && { log "ABORT file present"; exit 2; }
  local hb; hb=$(python3 -c "import json;print(int(json.load(open('$RUN/watchdog.hb'))['t_unix']))" 2>/dev/null || echo 0)
  (( $(date +%s) - hb <= 10 )) || { log "watchdog heartbeat stale"; exit 2; }
}
finish() { pkill -x stress-ng; $SMU restore > "$L/restore.json"; log "restored stock"; }
trap finish EXIT

guard
systemctl is-active -q cyan-skillfish-governor-smu && { log "community governor active: stop it first"; exit 3; }
K0=$(journalctl -k --no-pager -o cat | wc -l)
$SMU apply "$F" "$SC" 75 $OC > "$L/apply.json" || { log "apply refused"; trap - EXIT; exit 3; }
taskset -c "$CPUS" stress-ng --cpu "$NLOAD" --cpu-method matrixprod --timeout 16s --quiet & P=$!; sleep 6
for i in 1 2 3; do $SMU status > "$L/readback_load_$i.json"; [ $i -lt 3 ] && sleep 3; done; wait $P
read -r VHI VLO < <(python3 -c "
import json; v=[json.load(open('$L/readback_load_%d.json' % i))['before']['cpu_vid_mv'] for i in (1,2,3)]; print(max(v), min(v))")
log "freq $F scale $SC load cpus $CPUS ($NLOAD threads): VID $VLO-$VHI mV, cores $(python3 -c "import json;print(json.load(open('$L/readback_load_2.json'))['before']['core_mhz'])")"
(( VHI > VCAP )) && { verdict "REFUSED measured VID $VHI > cap $VCAP"; exit 1; }

guard
taskset -c "$CPUS" stress-ng --cpu "$NLOAD" --cpu-method all --verify --timeout "${T}s" --metrics-brief \
  > "$L/stress.log" 2>&1; rc=$?
journalctl -k --no-pager -o cat | tail -n +$((K0 + 1)) > "$L/kmsg.txt"
mce=$(grep -Eic "mce|hardware error|machine check" "$L/kmsg.txt")
oops=$(grep -Eic "oops|segfault|general protection|BUG:" "$L/kmsg.txt")
if [ -e $RUN/abort.json ]; then verdict "FAIL watchdog abort: $(cat $RUN/abort.json) (mce lines $mce)"; exit 1; fi
if (( rc != 0 )) || ! grep -q "failed: 0" "$L/stress.log"; then verdict "FAIL stress-ng rc=$rc (mce lines $mce)"; exit 1; fi
if (( mce + oops > 0 )); then verdict "FAIL kernel log: mce lines $mce, oops lines $oops"; exit 1; fi
verdict "PASS ${T}s, VID $VLO-$VHI mV, $NLOAD threads on $CPUS"
