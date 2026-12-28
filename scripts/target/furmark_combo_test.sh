#!/usr/bin/env bash
# furmark_combo_test.sh SESSION [SOFT_C=73]
# Supervised staged worst case (2026-11-13): all-core CPU load + FurMark on the GPU.
#   0-120 s   stress-ng cpu matrixprod --verify on all CPUs alone   (CPU 3500/-25, GPU 1850@850 flat, 40 CU)
#   120-360 s + FurMark (furmark-vk 1920x1080) at the 1850 MHz cap
#   360-600 s FurMark at the 2000@900 flat cap (FurMark stopped, GPU point switched, FurMark restarted; CPU load continues)
# Soft stop: any of Tctl / GPU edge / board sensors >= SOFT_C in the watchdog heartbeat -> everything stopped.
# The watchdog itself must run with BC250_WD_THRESHOLD_C <= 75 for this test. Restores stock on exit.
set -uo pipefail
S=$1; SOFT=${2:-73}
B=/home/user/bc250-atlas; O=$B/data/raw/$S/furmark_combo; HB=/run/bc250-atlas/watchdog.hb
mkdir -p "$O"; chown -R user:user "$B/data/raw/$S"
log() { echo "$(date +%s.%N) $*" | tee -a "$O/steps.log"; }
K0=$(journalctl -k --no-pager -o cat | wc -l)
SPID=""
finish() {
  pkill -INT -x furmark; [ -n "$SPID" ] && kill "$SPID" 2>/dev/null; sleep 3; pkill -KILL -x furmark; pkill -x stress-ng
  "$B/scripts/profile.sh" restore > "$O/restore.txt" 2>&1
  journalctl -k --no-pager -o cat | tail -n +$((K0 + 1)) | grep -v 'Unsupported clock type' > "$O/kmsg.txt"
  log "end"; chown -R user:user "$B/data/raw/$S"
}
trap finish EXIT
hot() {  # prints the first sensor >= SOFT in the heartbeat, if any
  python3 -c "import json,sys; d=json.load(open('$HB')); h=[f'{k}={v}' for k,v in d.items() if k!='t_unix' and isinstance(v,(int,float)) and v>=$SOFT]; print(' '.join(h))" 2>/dev/null
}
furmark_start() {
  runuser -u user -- env DISPLAY=:0 XAUTHORITY="$XA" XDG_RUNTIME_DIR=/run/user/1000 HOME=/home/user \
    furmark --demo furmark-vk --width 1920 --height 1080 --max-time "$1" --no-score-box --print-render-speed \
    > "$O/furmark_$2.log" 2>&1 &
}
wait_until() {  # wait_until T_END: watch temperatures each second until the stage ends
  while [ "$(date +%s)" -lt "$1" ]; do
    H=$(hot); [ -n "$H" ] && { log "SOFT STOP $H"; exit 3; }
    sleep 1
  done
}
"$B/scripts/profile.sh" apply 3500 -25 1850 850 40 977 1000 flat > "$O/apply.txt" 2>&1 || { cat "$O/apply.txt"; exit 1; }
XA=$(python3 -c "import sys; sys.path.insert(0, '$B/scripts'); import runner; print(runner.find_xauthority() or '')")
T0=$(date +%s)
log "stage A: CPU all-core alone"
stress-ng --cpu "$(nproc)" --cpu-method matrixprod --verify -t 600 --metrics-brief > "$O/stress.log" 2>&1 & SPID=$!
wait_until $((T0 + 120))
log "stage B: + FurMark at 1850@850 flat"
furmark_start 240 b1850
wait_until $((T0 + 360))
log "stage C: switch GPU to 2000@900 flat"
pkill -INT -x furmark; sleep 3; pkill -KILL -x furmark
"$B/scripts/gpu_state.py" restore >> "$O/apply.txt" 2>&1
"$B/scripts/gpu_state.py" apply 2000 900 40 flat >> "$O/apply.txt" 2>&1 || { log "GPU apply 2000 failed"; exit 1; }
furmark_start $((T0 + 600 - $(date +%s))) c2000
wait_until $((T0 + 600))
wait "$SPID"; echo "stress rc=$?" >> "$O/stress.log"; SPID=""
log "completed"
