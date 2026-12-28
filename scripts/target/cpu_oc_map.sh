#!/usr/bin/env bash
# Phase 2.4b — CPU frequency x minimum-VID map above stock (run as root, watchdog active, GPU governor STOPPED,
# collector running):   [VCAP=1250] cpu_oc_map.sh SESSION "3600 3700 ..." [TEMP=85]
# For each frequency (ascending): start at the least negative F-VID scale whose upstream-model VID estimate is
# <= VCAP (the highest voltage allowed), then descend in steps of 5 with cpu_uv_step.sh until the first failure
# (which restores stock) or scale -50. The last passing scale per frequency is the minimum-VID point.
# If the START scale already fails, the frequency is not reachable under VCAP: stop the ascent.
# VID floor (added 2026-11-08 after a total board hang at 3600 MHz / 931 mV, S28): a higher frequency cannot be
# stable below the minimum VID that passed at the previous frequency, so before each step the next VID is
# predicted (last measured VID + last measured delta, or upstream-model delta x 0.75 for the first step) and the
# descent stops when the prediction is <= FLOOR. FLOOR starts at $FLOOR0 (mV, env) and becomes the minimum passing
# VID of each completed frequency. Failing steps can hang the board: run only with the operator present.
# Bounded mode (added 2026-11-08 after a second hang at 3900 MHz / 1068 mV, S29; revised after the perf-reviewer
# review of the same day): with EDGE0 (mV, last passing VID at a frequency where the next step failed) and EDGE_F0
# (that frequency) the edge at F is predicted as EDGE0 + SLOPE * (F - EDGE_F0) / 100. SLOPE default 75 mV/100 MHz =
# upper end of the slopes compatible with the measured (fail, pass] edge intervals (V-f curves are convex). The
# margin is max(MARGIN mV, 2 x last measured step delta) because the VID step per scale unit grows with frequency
# (18 mV at 3500, 38 mV at 4000). A step is skipped if its PREDICTED VID is below edge + margin, and it fails before
# any validation load if its MEASURED VID is (VMIN passed to cpu_uv_step.sh). SMIN (default -45) is the most
# negative scale applied: a precaution (both hangs were at -50, both clean failures at -45; n=2, not separable from
# the VID). Recovery: the TCO watchdog was armed in S28 and did not reset the board (n=1; in S29 it was not armed;
# hardlockup_panic did not fire in either): assume no automatic recovery from these hangs.
# Unattended runs are allowed only in bounded mode (EDGE0 set, SMIN >= -45); anything else (edge search) requires
# USER_PRESENT=1 in the same invocation, logged in steps.log.
set -uo pipefail
S=${1:?session}; FREQS=${2:?freq list}; TEMP=${3:-85}; export VCAP=${VCAP:-1250}; FLOOR=${FLOOR0:-0}
SMIN=${SMIN:--45}; EDGE0=${EDGE0:-}; EDGE_F0=${EDGE_F0:-}; SLOPE=${SLOPE:-75}; MARGIN=${MARGIN:-50}
USER_PRESENT=${USER_PRESENT:-0}
BASE=/home/user/bc250-atlas; OUT=$BASE/data/raw/$S/uv; mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/steps.log"; }
start_scale() { python3 -c "
import sys; sys.path.insert(0, '$BASE/scripts'); from cpu_smu import est_vid
ok = [s for s in range(0, -51, -1) if est_vid($1, s) <= $VCAP]
print(ok[0] if ok else 'none')"; }

vid_of() { python3 -c "
import glob, json; f = sorted(glob.glob('$OUT/f$1_s$2/readback_load_[123].json')) or ['$OUT/f$1_s$2/readback_load.json']
print(min(json.load(open(x))['before']['cpu_vid_mv'] for x in f))"; }   # lowest sample: conservative prediction
model_delta() { python3 -c "
import sys; sys.path.insert(0, '$BASE/scripts'); from cpu_smu import est_vid
print(round(0.75 * (est_vid($1, $2 - 5) - est_vid($1, $2))))"; }
model_vid() { python3 -c "
import sys; sys.path.insert(0, '$BASE/scripts'); from cpu_smu import est_vid
print(round(est_vid($1, $2)))"; }
edge_pred() { [ -n "$EDGE0" ] && echo $(( EDGE0 + SLOPE * ($1 - EDGE_F0) / 100 )) || echo 0; }
if [ "$USER_PRESENT" != 1 ] && { [ -z "$EDGE0" ] || [ "$SMIN" -lt -45 ]; }; then
  log "refused: edge search (no EDGE0 or SMIN < -45) needs USER_PRESENT=1 (hangs need a physical power cycle)"; exit 5
fi
log "oc map start: freqs [$FREQS] VCAP=$VCAP TEMP=$TEMP FLOOR0=$FLOOR SMIN=$SMIN EDGE0=$EDGE0@$EDGE_F0 SLOPE=$SLOPE MARGIN=$MARGIN USER_PRESENT=$USER_PRESENT"
for F in $FREQS; do
  s=$(start_scale "$F")
  [ "$s" = none ] && { log "f$F: no scale >= -50 with estimated VID <= $VCAP: stop"; break; }
  s=$(( (s - 4) / 5 * 5 ))      # round to a multiple of 5 toward more negative (never above VCAP)
  first=1; best=""; bestv=""; lastv=""; prevv=""; EP=$(edge_pred "$F")
  while [ "$s" -ge "$SMIN" ]; do
    if [ -n "$lastv" ]; then
      if [ -n "$prevv" ]; then d=$(( lastv - prevv )); else d=$(model_delta "$F" $(( s + 5 ))); fi
      pred=$(( lastv + d ))
    else pred=$(model_vid "$F" "$s"); d=$(model_delta "$F" "$s"); fi
    m=$(( 2 * (d < 0 ? -d : d) )); [ "$m" -lt "$MARGIN" ] && m=$MARGIN
    EMIN=0; [ "$EP" -gt 0 ] && EMIN=$(( EP + m ))
    if [ "$pred" -le "$FLOOR" ]; then log "f$F s$s: predicted VID $pred mV <= floor $FLOOR mV: stop descent"; break; fi
    if [ "$pred" -lt "$EMIN" ]; then log "f$F s$s: predicted VID $pred mV < predicted edge $EP + margin $m = $EMIN mV: stop descent"; break; fi
    VMIN=$EMIN $BASE/scripts/cpu_uv_step.sh "$S" "$s" "$F" "$TEMP"; rc=$?
    if [ $rc -eq 0 ]; then best=$s; first=0; prevv=$lastv; lastv=$(vid_of "$F" "$s"); bestv=$lastv
      s=$(( s - 5 )); sleep 20; continue; fi
    [ $rc -eq 2 ] && { log "f$F: guard abort: stop everything"; break 2; }
    [ $rc -eq 3 ] && { log "f$F s$s: apply refused (cap)"; }
    break
  done
  if [ -z "$best" ]; then log "f$F: no passing scale (start failed or bounded out) -> stop ascent"; break; fi
  log "f$F: minimum passing scale $best ($bestv mV)"; FLOOR=$bestv
  sleep 30
done
$BASE/scripts/cpu_smu.py "$OUT/smu.jsonl" restore > "$OUT/final_restore.json"
log "oc map finished, stock restored"
