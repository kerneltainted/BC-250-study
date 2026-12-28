#!/usr/bin/env bash
# Phase 3 profile = CPU SMU point + GPU governor-capped point (gpu_state.py), one SMU user at a time (root).
#   profile.sh apply FREQ SCALE GPU_MHZ GPU_MV CUS VID_LO VID_HI [flat]   (flat: GPU VID constant, gpu_state.py)
#       stop community governor + fixed instance -> CPU point (cpu_smu.py; SCALE 0 and FREQ 3500 = stock, restore only)
#       -> CPU VID read back under an 8 s all-core load, must be in [VID_LO, VID_HI] -> GPU point (gpu_state.py apply)
#       -> marker /run/bc250-atlas/profile.json. Any failure: everything restored, exit 1.
#   profile.sh restore   fixed instance stopped, stock dispatch, CPU SMU defaults, community governor restarted
#   profile.sh status    GPU hwmon/unit check (gpu_state.py status) + marker -> PROFILE_OK / PROFILE_BAD
# The CPU VID cannot be re-read per run while the GPU governor instance runs (cpu_smu.py would be a second SMU
# user): it is verified at apply; SMU CPU settings are runtime-persistent until restore or reboot.
set -uo pipefail
B=/home/user/bc250-atlas/scripts; RUN=/run/bc250-atlas; LOG=$RUN/profile_smu.jsonl; MARK=$RUN/profile.json
mkdir -p $RUN
stop_all() { systemctl stop cyan-skillfish-governor-smu; sleep 1; $B/gpu_state.py restore; }
case ${1:-status} in
apply)
  F=$2; SC=$3; GM=$4; GV=$5; CU=$6; VLO=$7; VHI=$8; FL=${9:-}
  rm -f $MARK; stop_all
  if [ "$F" = 3500 ] && [ "$SC" = 0 ]; then $B/cpu_smu.py $LOG restore >/dev/null || exit 1
  else OC=""; [ "$F" -gt 3500 ] && OC="--oc"   # cpu_smu.py refuses F > 3500 without --oc (8c OC point 3700, 2026-11-11)
    $B/cpu_smu.py $LOG apply "$F" "$SC" 75 $OC >/dev/null || { $B/cpu_smu.py $LOG restore >/dev/null; exit 1; }; fi
  stress-ng --cpu "$(nproc)" --cpu-method matrixprod -t 8 --quiet & sleep 6
  V=$($B/cpu_smu.py $LOG status | python3 -c 'import json,sys;print(json.load(sys.stdin)["before"]["cpu_vid_mv"])'); wait
  if ! [ "${V:-0}" -ge "$VLO" ] 2>/dev/null || ! [ "$V" -le "$VHI" ]; then
    $B/cpu_smu.py $LOG restore >/dev/null; echo "CPU VID ${V:-?} outside [$VLO,$VHI] -> restored"; exit 1; fi
  $B/gpu_state.py apply "$GM" "$GV" "$CU" $FL || { $B/cpu_smu.py $LOG restore >/dev/null; echo "GPU apply failed -> restored"; exit 1; }
  printf '{"cpu_mhz": %s, "cpu_scale": %s, "cpu_vid_mv": %s, "gpu_mhz": %s, "gpu_mv": %s, "cus": %s, "gpu_flat": "%s"}\n' \
    "$F" "$SC" "$V" "$GM" "$GV" "$CU" "$FL" > $MARK
  echo "profile applied: CPU $F/$SC VID $V mV, GPU cap $GM@$GV CU $CU $FL" ;;
restore)
  rm -f $MARK; stop_all
  $B/cpu_smu.py $LOG restore | python3 -c 'import json,sys
try: d=json.load(sys.stdin); print("cpu restore:", {k: d.get(k) for k in ("ok","after") if k in d} or d)
except Exception as e: print("cpu restore output unparsable:", e)'
  systemctl start cyan-skillfish-governor-smu; sleep 3
  echo "profile restored: CPU SMU defaults, community governor $(systemctl is-active cyan-skillfish-governor-smu)" ;;
status)
  G=$($B/gpu_state.py status 2>&1); echo "$G"
  if [ -e $MARK ] && echo "$G" | grep -q GPUSTATE_OK; then cat $MARK; echo PROFILE_OK; else echo PROFILE_BAD; fi ;;
*) sed -n 2,11p "$0"; exit 2 ;;
esac
