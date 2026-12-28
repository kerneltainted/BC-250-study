#!/usr/bin/env bash
# Phase 2.5 — per-core verification after the 8-core unlock (CPU at STOCK SMU settings), before any other load.
# Run as root via systemd-run, watchdog active, GPU governor STOPPED (keeps the SMU free and the GPU quiet),
# collector running, OPERATOR PRESENT:   cpu_core_verify.sh SESSION [SECONDS_PER_CORE=120]
# For each physical core (both SMT siblings, pinned with taskset):
#   stress-ng cpu all methods --verify, stress-ng matrix --verify (60 s), effective clock per logical CPU
#   (perf cycles / task-clock on a 20 s matrixprod), cpufreq / cpuidle presence per logical CPU.
# Then all cores: cpu all --verify 300 s, 7z b, STREAM (all cores), kernel log scan.
# Stops at the first failure (exit 1) and names the core; nothing is written to the SMU here.
set -uo pipefail
S=${1:?session}; T=${2:-120}
BASE=/home/user/bc250-atlas; OUT=$BASE/data/raw/$S/cores; TOOLS=/home/user/bc250-tools; RUN=/run/bc250-atlas
mkdir -p "$OUT"; NTH=$(nproc)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/steps.log"; }
guard() {
  [ -e $RUN/abort.json ] && { log "ABORT file present"; exit 2; }
  local hb; hb=$(python3 -c "import json;print(int(json.load(open('$RUN/watchdog.hb'))['t_unix']))" 2>/dev/null || echo 0)
  (( $(date +%s) - hb <= 10 )) || { log "watchdog heartbeat stale"; exit 2; }
}
fail() { log "FAIL: $*"; pkill -x stress-ng; pkill -x 7zz; exit 1; }

K0=$(journalctl -k --no-pager -o cat | wc -l)
lscpu > "$OUT/lscpu.txt"; lscpu -p=CPU,CORE,SOCKET,NODE,CACHE > "$OUT/lscpu_p.txt"
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  n=${c##*cpu}
  echo "cpu$n online=$(cat $c/online 2>/dev/null || echo 1) cpufreq=$([ -d $c/cpufreq ] && echo yes || echo no)" \
       "cpuidle=$([ -d $c/cpuidle ] && ls $c/cpuidle | tr '\n' ' ' || echo no)" \
       "core_id=$(cat $c/topology/core_id) siblings=$(cat $c/topology/thread_siblings_list)"
done | sort -V > "$OUT/cpu_inventory.txt"
log "start nproc=$NTH cores=$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l) T=$T"

for core in $(lscpu -p=CORE | grep -v '^#' | sort -un); do
  cpus=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, -v k="$core" '$2==k{print $1}' | paste -sd,)
  n=$(echo "$cpus" | tr ',' '\n' | wc -l); L=$OUT/core$core; mkdir -p "$L"
  guard; log "core $core cpus $cpus: cpu all --verify ${T}s"
  taskset -c "$cpus" stress-ng --cpu "$n" --cpu-method all --verify --timeout "${T}s" --metrics-brief \
    > "$L/cpu_all.txt" 2>&1 || fail "core $core (cpus $cpus) stress-ng cpu all rc=$?"
  guard; taskset -c "$cpus" stress-ng --matrix "$n" --verify --timeout 60s --metrics-brief \
    > "$L/matrix.txt" 2>&1 || fail "core $core (cpus $cpus) stress-ng matrix rc=$?"
  guard; perf stat -A -x, -C "$cpus" -e cycles,task-clock -o "$L/perf_clock.csv" -- \
    taskset -c "$cpus" stress-ng --cpu "$n" --cpu-method matrixprod --verify --timeout 20s --metrics-brief \
    > "$L/mp20.txt" 2>&1 || fail "core $core (cpus $cpus) matrixprod/perf rc=$?"
  ghz=$(awk -F, '$4=="cycles"{c[$1]=$2} $4=="task-clock"{t[$1]=$2} END{for(k in c) printf "%s=%.3f ", k, c[k]/t[k]/1e6}' "$L/perf_clock.csv")
  log "core $core PASS (effective GHz: $ghz)"
  sleep 10
done

guard; log "all cores: cpu all --verify 300 s"
stress-ng --cpu "$NTH" --cpu-method all --verify --timeout 300s --metrics-brief > "$OUT/all_cpu_all.txt" 2>&1 \
  || fail "all-core stress-ng cpu all rc=$?"
guard; $TOOLS/bin/7zz b -mmt"$NTH" > "$OUT/all_7z.txt" 2>&1 || fail "7z rc=$?"
grep -qi "error" "$OUT/all_7z.txt" && fail "7z reported error"
guard; NC=$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l)
OMP_NUM_THREADS=$NC OMP_PROC_BIND=spread $TOOLS/bin/stream > "$OUT/all_stream.txt" 2>&1 || fail "stream rc=$?"
grep -q "Solution Validates" "$OUT/all_stream.txt" || fail "stream validation"
journalctl -k --no-pager -o cat | tail -n +$((K0 + 1)) > "$OUT/kmsg.txt"
grep -Eiq "mce|hardware error|machine check|oops|segfault|general protection|BUG:" "$OUT/kmsg.txt" && fail "kernel log"
log "all cores PASS (7z $(awk '/^Tot:/{print $NF}' "$OUT/all_7z.txt") MIPS)"
