#!/usr/bin/env bash
# Phase 2.5c — thermal limit of the 8-core CPU.
# Run as root, watchdog active, GPU governor STOPPED, collector running. OPERATOR PRESENT for points above stock.
#   cpu_thermal_probe.sh SESSION "F:SCALE[:SMUTEMP] ..." [SECONDS=900] [SOFT=78]
# SMUTEMP (default 85) = the SMU CPU/GPU max-temperature limit set by cpu_smu.py apply (firmware throttle): with a
# value below SOFT the firmware itself should hold Tctl by lowering the clock ("thermally limited OC"); the
# effective clock is then read from the collector (cpu_mhz_mean) and the readback.
# For each point: cool down to <= 45 C, apply (cpu_smu.py apply F SCALE 85 [--oc]), readback VID/clock under load,
# then stress-ng matrixprod on all CPUs with --verify for SECONDS while Tctl (k10temp) and SoC PPT (amdgpu
# power1_input, software, not validated) are sampled at 1 Hz. The probe stops itself at SOFT C (below the 80 C
# watchdog abort, so the watchdog never fires and the sequence continues): 'time to SOFT' is then the burst limit.
# Per point: probe.csv (t, tctl, ppt) + summary line (completed?, t_to_soft, plateau = median of the last 60 s, max,
# stress-ng verify result). Sustained limit = points that complete SECONDS with plateau <= 75 C (gate under the 80 C abort, from 11/11);
# burst limit = how long a point lasts before SOFT. Stock is restored after every point (cpu_smu.py restore).
set -uo pipefail
S=${1:?session}; POINTS=${2:?points F:SCALE ...}; SECS=${3:-900}; SOFT=${4:-78}
BASE=/home/user/bc250-atlas; OUT=$BASE/data/raw/$S/thermal; RUN=/run/bc250-atlas
SMU="$BASE/scripts/cpu_smu.py $OUT/smu.jsonl"
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/probe.log"; }
hw() { for d in /sys/class/hwmon/hwmon*; do [ "$(cat $d/name)" = "$1" ] && { echo $d; return; }; done; }
K10=$(hw k10temp); AMD=$(hw amdgpu)
tctl() { echo $(( $(cat $K10/temp1_input) / 1000 )); }
ppt() { awk '{printf "%.1f", $1/1e6}' $AMD/power1_input 2>/dev/null || echo nan; }
guard() {
  [ -e $RUN/abort.json ] && { log "ABORT file present: stop"; return 1; }
  local hb; hb=$(python3 -c "import json;print(int(json.load(open('$RUN/watchdog.hb'))['t_unix']))" 2>/dev/null || echo 0)
  (( $(date +%s) - hb <= 10 )) || { log "watchdog heartbeat stale: stop"; return 1; }
}
systemctl is-active -q cyan-skillfish-governor-smu && { log "GPU governor active: refuse (one SMU tool at a time)"; exit 3; }
log "probe start: points [$POINTS] SECS=$SECS SOFT=$SOFT"
for P in $POINTS; do
  IFS=: read -r F SC ST <<< "$P"; ST=${ST:-85}; TAG="f${F}_s${SC}_t${ST}"; D=$OUT/$TAG; mkdir -p "$D"
  guard || break
  for i in $(seq 1 120); do [ "$(tctl)" -le 45 ] && break; sleep 5; done
  OC=""; [ "$F" -gt 3500 ] && OC="--oc"
  $SMU apply "$F" "$SC" "$ST" $OC > "$D/apply.json" 2>&1 || { log "$TAG apply refused/failed: $(tail -1 $D/apply.json)"; $SMU restore > "$D/restore.json"; continue; }
  stress-ng --cpu "$(nproc)" --cpu-method matrixprod --verify --metrics-brief --timeout "${SECS}s" > "$D/stress.log" 2>&1 &
  SP=$!; t0=$(date +%s); echo "t_s,tctl_c,ppt_w" > "$D/probe.csv"; soft=""
  # readback under load in the background, so the 1 Hz Tctl samples start at t = 0 (S56 started at t = 8 s)
  ( sleep 8; $SMU status > "$D/readback_load.json" 2>&1 ) & RB=$!
  while kill -0 $SP 2>/dev/null; do
    t=$(( $(date +%s) - t0 )); T=$(tctl); echo "$t,$T,$(ppt)" >> "$D/probe.csv"
    if [ "$T" -ge "$SOFT" ]; then soft=$t; kill -INT $SP; log "$TAG soft limit $SOFT C reached at t=${t}s: stop"; break; fi
    guard || { kill -INT $SP; break; }
    sleep 1
  done
  wait $SP; rc=$?; wait $RB 2>/dev/null
  $SMU restore > "$D/restore.json"
  # stress-ng prints "failed: 0" on success: match it exactly; a case-insensitive "FAILED" would match that line too
  vok=$(grep -q "failed: 0" "$D/stress.log" && ! grep -qi "verification fail\|fail:" "$D/stress.log" && echo ok || echo FAIL)
  sum=$(python3 - "$D/probe.csv" "$D/readback_load.json" <<'EOF'
import csv, json, statistics, sys
r = list(csv.DictReader(open(sys.argv[1])))
t = [int(x["t_s"]) for x in r]; T = [int(x["tctl_c"]) for x in r]
p = [float(x["ppt_w"]) for x in r if x["ppt_w"] != "nan"]
last = [T[i] for i in range(len(T)) if t[i] >= t[-1] - 60]
try:
    rb = json.load(open(sys.argv[2])).get("before", {}); vid = rb.get("cpu_vid_mv"); mhz = rb.get("core_mhz")
except Exception:
    vid, mhz = None, None
print(f"dur={t[-1] if t else 0}s plateau={statistics.median(last) if last else 'nan'} max={max(T) if T else 'nan'} "
      f"ppt_med_last60={statistics.median(p[-60:]) if p else 'nan'} vid={vid} mhz={mhz}")
EOF
)
  log "$TAG done: completed=$([ -z "$soft" ] && [ $rc -eq 0 ] && echo yes || echo no) t_to_soft=${soft:-none} verify=$vok $sum"
  sleep 20
done
$SMU restore > "$OUT/final_restore.json"
log "probe finished, stock restored"
