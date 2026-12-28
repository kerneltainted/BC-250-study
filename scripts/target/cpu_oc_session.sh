#!/usr/bin/env bash
# Phase 2.4b session wrapper (run as root via systemd-run, GPU governor already STOPPED):
#   VCAP=1250 cpu_oc_session.sh SESSION "3600 3700 ..."
# Runs cpu_oc_map.sh (which restores stock SMU at the end), then restarts the GPU governor.
set -uo pipefail
S=${1:?session}; FREQS=${2:?freqs}
BASE=/home/user/bc250-atlas; OUT=$BASE/data/raw/$S/uv; mkdir -p "$OUT"
[ -s "$BASE/data/raw/$S/env.json" ] || /usr/bin/python3 -I $BASE/scripts/env_collect.py > "$BASE/data/raw/$S/env.json"
"$BASE/scripts/cpu_oc_map.sh" "$S" "$FREQS" 75   # SMU CPU/GPU max temp (watchdog aborts at 75 too)
systemctl start cyan-skillfish-governor-smu; sleep 2
echo "$(date -u +%FT%TZ) session end, governor $(systemctl is-active cyan-skillfish-governor-smu)" >> "$OUT/steps.log"
chown -R user:user "$BASE/data/raw/$S"
