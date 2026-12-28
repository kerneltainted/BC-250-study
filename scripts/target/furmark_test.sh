#!/usr/bin/env bash
# furmark_test.sh SESSION TAG SECONDS [profile.sh apply args...]
# Supervised FurMark stress (Vulkan demo furmark-vk, 1920x1080, X display :0) on one profile; no profile args means
# Stock-community. Goal: which sensor trips the board protection seen with FurMark on 2026-11-07. Needs the watchdog and
# the collector running (remote.sh wd-start / col-start). Restores the stock state on exit, also on abort or Ctrl-C.
set -uo pipefail
S=$1; TAG=$2; T=$3; shift 3
B=/home/user/bc250-atlas; O=$B/data/raw/$S/furmark/$TAG
mkdir -p "$O"; chown -R user:user "$B/data/raw/$S"
finish() {
  pkill -INT -x furmark; sleep 3; pkill -KILL -x furmark
  "$B/scripts/profile.sh" restore > "$O/restore.txt" 2>&1
  journalctl -k --no-pager -o cat | tail -n +$((K0 + 1)) | grep -v 'Unsupported clock type' > "$O/kmsg.txt"
  chown -R user:user "$B/data/raw/$S"
}
K0=$(journalctl -k --no-pager -o cat | wc -l)
trap finish EXIT
if [ $# -gt 0 ]; then "$B/scripts/profile.sh" apply "$@" > "$O/apply.txt" 2>&1 || { cat "$O/apply.txt"; exit 1; }
else "$B/scripts/profile.sh" restore > "$O/apply.txt" 2>&1; fi
"$B/scripts/profile.sh" status >> "$O/apply.txt" 2>&1
XA=$(python3 -c "import sys; sys.path.insert(0, '$B/scripts'); import runner; print(runner.find_xauthority() or '')")
echo "XAUTHORITY=$XA" >> "$O/apply.txt"
date +%s.%N > "$O/t_start"
runuser -u user -- env DISPLAY=:0 XAUTHORITY=$XA XDG_RUNTIME_DIR=/run/user/1000 HOME=/home/user \
  timeout -s INT $((T + 30)) furmark --demo furmark-vk --width 1920 --height 1080 --max-time "$T" --no-score-box \
  --print-render-speed --log-gpu-data --log-gpu-data-filename "$O/furmark_gpu.csv" > "$O/furmark.log" 2>&1
echo "rc=$?" >> "$O/furmark.log"
date +%s.%N > "$O/t_end"
