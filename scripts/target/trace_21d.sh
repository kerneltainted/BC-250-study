#!/usr/bin/env bash
# Phase 2.1d — tracing session (read-only observability, no SMU / voltage / governor changes).
# Run as root, ONLY with the independent watchdog active and no other benchmark running:
#   systemd-run --unit=bc250-trace /usr/bin/bash /home/user/bc250-atlas/scripts/trace_21d.sh SESSION [STEPS]
# STEPS: comma list from: env,gov_ctxt,sched_cpu,timerlat,timerlat2,hwlat,pipe,ibs   (default: all but timerlat2)
# Output: /home/user/bc250-atlas/data/raw/SESSION/<step>/...
# Questions (review 2026-11-07, S21 §3 I1/I2, T4): slow mode of cyclictest vs base_slice and the GPU
# governor (CFS co-runner hypothesis), firmware stalls (hwlat), real placement of pipe workers,
# load latency / lines in flight for STREAM per CCX (IBS via perf mem).
# Safety: every step restores tracefs (current_tracer=nop, events off, tracing_on as found, buffer
# cleared) and base_slice_ns=2800000 on exit, also on error/abort (trap). Aborts if the watchdog
# heartbeat is stale or an abort file exists.
set -uo pipefail
S=${1:?session}
STEPS=${2:-env,gov_ctxt,sched_cpu,timerlat,hwlat,pipe,ibs}
BASE=/home/user/bc250-atlas
OUT=$BASE/data/raw/$S
TOOLS=/home/user/bc250-tools
T=/sys/kernel/tracing
DBG=/sys/kernel/debug/sched
RUN=/run/bc250-atlas
mkdir -p "$OUT"
LOG=$OUT/trace.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

TRACING_ON0=$(cat $T/tracing_on)
SLICE0=2800000
restore() {
  echo nop > $T/current_tracer 2>/dev/null
  echo 0 > $T/events/enable 2>/dev/null
  echo > $T/set_event 2>/dev/null
  echo "$TRACING_ON0" > $T/tracing_on 2>/dev/null
  echo > $T/trace 2>/dev/null
  echo $SLICE0 > $DBG/base_slice_ns 2>/dev/null
  pkill -x stress-ng 2>/dev/null; pkill -x cyclictest 2>/dev/null; pkill -x bpftrace 2>/dev/null
  log "restore: tracer=$(cat $T/current_tracer) tracing_on=$(cat $T/tracing_on) base_slice=$(cat $DBG/base_slice_ns)"
}
trap 'restore' EXIT
trap 'log "signal: abort"; exit 130' INT TERM

guard() {   # watchdog must be alive and no abort pending
  [ -e $RUN/abort.json ] && { log "ABORT file present: stop"; exit 2; }
  local hb now
  hb=$(python3 -c "import json;print(int(json.load(open('$RUN/watchdog.hb'))['t_unix']))" 2>/dev/null || echo 0)
  now=$(date +%s)
  (( now - hb <= 10 )) || { log "watchdog heartbeat stale ($((now - hb)) s): stop"; exit 2; }
}
want() { [[ ",$STEPS," == *",$1,"* ]]; }

N=$(nproc)
# stdout redirected, otherwise $(LOAD ..) would wait for stress-ng to exit
LOAD() { stress-ng --cpu "$N" --cpu-method matrixprod --timeout "$1"s --quiet >/dev/null 2>&1 & echo $!; }
STOP() { kill "$1" 2>/dev/null; for _ in 1 2 3 4 5; do kill -0 "$1" 2>/dev/null || break; sleep 1; done; pkill -x stress-ng 2>/dev/null; true; }
CYC() {   # same command as runner b_cyclic, interval 1000
  cyclictest --default-system --mlockall --smp --policy=fifo --priority=90 --interval=1000 --distance=0 \
    --duration="$1" --histogram=2000 --quiet --json="$2"
}
GOV=$(pgrep -o -f /usr/local/bin/cyan-skillfish-governor-smu)

ctxt() {  # sum voluntary/nonvoluntary ctxt switches over all governor threads
  local v=0 nv=0
  for st in /proc/$GOV/task/*/status; do
    v=$((v + $(awk '/^voluntary_ctxt_switches/{print $2}' "$st")))
    nv=$((nv + $(awk '/^nonvoluntary_ctxt_switches/{print $2}' "$st")))
  done
  echo "$v $nv"
}

# ------------------------------------------------------------------ env
if want env; then
  guard; mkdir -p "$OUT/env"
  { uname -a; cat /proc/cmdline; echo "governor pid=$GOV"; ls /proc/$GOV/task | tr '\n' ' '; echo
    taskset -cp "$GOV"; chrt -p "$GOV"; cat $T/available_tracers; cat $DBG/base_slice_ns
    bpftrace --version; trace-cmd --version 2>&1 | head -2; perf --version
    grep -H . /sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list | sort -u
    grep -H . /sys/devices/system/cpu/cpu*/topology/thread_siblings_list | sort -u
  } > "$OUT/env/env.txt" 2>&1
  log "env done"
fi

# ------------------------------------------------------------------ governor context switches
# 2 reps x (base, slice 10 ms), alternating; 60 s cyclictest under full load each.
if want gov_ctxt; then
  mkdir -p "$OUT/gov_ctxt"; echo "rep,cond,seconds,gov_vol,gov_nonvol" > "$OUT/gov_ctxt/gov_ctxt.csv"
  for rep in 1 2; do
    for cond in base slice_10ms; do
      guard
      [ $cond = slice_10ms ] && echo 10000000 > $DBG/base_slice_ns || echo $SLICE0 > $DBG/base_slice_ns
      L=$(LOAD 70); sleep 3
      read -r v0 nv0 < <(ctxt); t0=$(date +%s.%N)
      CYC 60 "$OUT/gov_ctxt/cyc-$cond-r$rep.json" > /dev/null
      read -r v1 nv1 < <(ctxt); t1=$(date +%s.%N)
      STOP "$L"
      echo "$rep,$cond,$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}'),$((v1 - v0)),$((nv1 - nv0))" >> "$OUT/gov_ctxt/gov_ctxt.csv"
      echo $SLICE0 > $DBG/base_slice_ns
      log "gov_ctxt rep$rep $cond: vol=$((v1 - v0)) nonvol=$((nv1 - nv0)) slice=$(cat $DBG/base_slice_ns)"
      sleep 20
    done
  done
fi

# ------------------------------------------------------------------ per-CPU switches during cyclictest
# bpftrace counts sched_switch per (cpu, prev_comm) while cyclictest runs: which CFS tasks preempt the
# load on each CPU (compare with the per-thread cyclictest histogram = hot CPUs). base and slice 10 ms.
if want sched_cpu; then
  mkdir -p "$OUT/sched_cpu"
  for cond in base slice_10ms; do
    guard
    [ $cond = slice_10ms ] && echo 10000000 > $DBG/base_slice_ns || echo $SLICE0 > $DBG/base_slice_ns
    L=$(LOAD 75); sleep 3
    timeout -s INT 64 bpftrace -q -e 'tracepoint:sched:sched_switch { @sw[cpu, args.prev_comm] = count(); }
      tracepoint:sched:sched_wakeup { @wk[cpu, args.comm] = count(); }' > "$OUT/sched_cpu/bpf-$cond.txt" 2>&1 &
    B=$!; sleep 2
    CYC 60 "$OUT/sched_cpu/cyc-$cond.json" > /dev/null
    wait "$B" 2>/dev/null; STOP "$L"
    echo $SLICE0 > $DBG/base_slice_ns
    log "sched_cpu $cond done"
    sleep 20
  done
fi

# ------------------------------------------------------------------ timerlat2 (review 2026-11-08 I4)
# Who owns the extra local timer interrupts on CPU 8/9 (~350/260 per s above tick + timerlat)? Same load and
# tracer as "timerlat", plus timer:hrtimer_expire_entry (field "function" = owner callback) and
# timer:hrtimer_start; 3 independent captures x 20 s (one capture = pseudo-replication).
if want timerlat2; then
  for k in 1 2 3; do
    guard; D="$OUT/timerlat2/cap$k"; mkdir -p "$D"
    echo $SLICE0 > $DBG/base_slice_ns
    L=$(LOAD 40); sleep 3
    cat $T/osnoise/timerlat_period_us > "$D/period_us.txt"
    trace-cmd record -q -p timerlat \
      -e sched:sched_switch -e sched:sched_wakeup \
      -e irq_vectors:local_timer_entry -e irq_vectors:local_timer_exit \
      -e timer:hrtimer_expire_entry -e timer:hrtimer_start \
      -b 40000 -o "$D/timerlat.dat" sleep 20 > "$D/record.log" 2>&1
    STOP "$L"
    echo nop > $T/current_tracer
    trace-cmd report -i "$D/timerlat.dat" 2>/dev/null | xz -T2 > "$D/report.txt.xz"
    rm -f "$D/timerlat.dat"*
    log "timerlat2 capture $k done ($(stat -c %s "$D/report.txt.xz") bytes)"
    sleep 30
  done
fi

# ------------------------------------------------------------------ timerlat (+ sched/irq events)
# timerlat runs its own per-CPU timer threads (like cyclictest, 1 ms); 20 s under full load, base slice.
# Records IRQ vs thread latency per sample and the scheduler/IRQ context around slow samples.
if want timerlat; then
  guard; mkdir -p "$OUT/timerlat"
  echo $SLICE0 > $DBG/base_slice_ns
  L=$(LOAD 40); sleep 3
  cat $T/osnoise/timerlat_period_us > "$OUT/timerlat/period_us.txt"
  trace-cmd record -q -p timerlat \
    -e sched:sched_switch -e sched:sched_wakeup -e irq:irq_handler_entry -e irq:irq_handler_exit \
    -e irq_vectors:local_timer_entry -e irq_vectors:local_timer_exit \
    -b 20000 -o "$OUT/timerlat/timerlat.dat" sleep 20 > "$OUT/timerlat/record.log" 2>&1
  STOP "$L"
  echo nop > $T/current_tracer
  trace-cmd report -i "$OUT/timerlat/timerlat.dat" 2>/dev/null | xz -T2 > "$OUT/timerlat/report.txt.xz"
  rm -f "$OUT/timerlat/timerlat.dat"*
  log "timerlat done ($(stat -c %s "$OUT/timerlat/report.txt.xz") bytes)"
  sleep 20
fi

# ------------------------------------------------------------------ hwlat (firmware / SMM stalls)
# 10 min, system otherwise idle (only collector/watchdog/governor). Default width 0.5 s / window 1 s.
if want hwlat; then
  guard; mkdir -p "$OUT/hwlat"
  echo > $T/trace
  echo 10 > $T/tracing_thresh
  echo hwlat > $T/current_tracer
  echo 1 > $T/tracing_on
  for i in $(seq 1 60); do sleep 10; guard; done
  cp $T/trace "$OUT/hwlat/trace.txt"; cat $T/tracing_max_latency > "$OUT/hwlat/max_latency_us.txt"
  echo nop > $T/current_tracer; echo 0 > $T/tracing_thresh
  log "hwlat done: max $(cat "$OUT/hwlat/max_latency_us.txt") us, samples $(grep -c 'inner/outer' "$OUT/hwlat/trace.txt")"
  sleep 10
fi

# ------------------------------------------------------------------ pipe placement (review T4)
if want pipe; then
  mkdir -p "$OUT/pipe"
  for spec in smt:0,1 same_ccx:0,2 cross_ccx:0,6; do
    guard; lab=${spec%%:*}; mask=${spec#*:}
    timeout -s INT 24 bpftrace -q -e 'tracepoint:sched:sched_switch
      / strncmp(args.next_comm, "stress-ng", 9) == 0 / { @[cpu, args.next_comm] = count(); }' \
      > "$OUT/pipe/bpf-$lab.txt" 2>&1 &
    B=$!; sleep 2
    stress-ng --pipe 1 --taskset "$mask" --timeout 20s --metrics-brief > "$OUT/pipe/stressng-$lab.txt" 2>&1
    wait "$B" 2>/dev/null
    log "pipe $lab ($mask) done"
    sleep 10
  done
fi

# ------------------------------------------------------------------ IBS load latency on STREAM (review I1)
# perf mem (IBS op) on STREAM 1t (CPU 0) and 3t on CCX0 (0,2,4): load latency by data source.
if want ibs; then
  mkdir -p "$OUT/ibs"
  for spec in 1t_c0:0 3t_ccx0:0,2,4; do
    guard; lab=${spec%%:*}; mask=${spec#*:}; n=$(echo "$mask" | tr ',' '\n' | wc -l)
    perf mem record -t load -o "$OUT/ibs/$lab.data" -- env OMP_NUM_THREADS=$n OMP_PROC_BIND=spread \
      taskset -c "$mask" $TOOLS/bin/stream > "$OUT/ibs/stream-$lab.txt" 2> "$OUT/ibs/record-$lab.log"
    perf mem report -i "$OUT/ibs/$lab.data" --stdio --sort=mem > "$OUT/ibs/report-$lab.txt" 2>/dev/null
    perf script -i "$OUT/ibs/$lab.data" -F weight,data_src 2>/dev/null | awk '
      { w=$1; $1=""; k=$0; n[k]++; s[k]+=w } END { for (k in n) printf "%d,%.1f,%s\n", n[k], s[k]/n[k], k }' \
      | sort -t, -k1,1nr > "$OUT/ibs/weight_by_src-$lab.csv"
    rm -f "$OUT/ibs/$lab.data"
    log "ibs $lab done"
    sleep 15
  done
fi

chown -R user:user "$OUT"
log "all steps done"
