#!/usr/bin/env python3
"""Benchmark runner for the BC-250 atlas. Run as root inside a systemd unit.

Usage: runner.py PLAN_JSON SESSION_DIR

The plan (generated on the lab node, already randomized, with interleaved stock
controls) is executed in order. For every cell:
  1. refuse to run unless the watchdog heartbeat is fresh (< 2 s) and no abort is latched;
  2. cool-down: wait until Tctl and GPU edge are below plan limits (and a minimum pause);
  3. start the benchmark in its own process group (registered for the watchdog);
  4. monitor heartbeat/abort while it runs; timeout -> invalid;
  5. parse metrics; append long-format rows to SESSION_DIR/results.csv.
Raw stdout/stderr of every run is kept in SESSION_DIR/runs/<run_id>.log.
This runner never writes to SMU, pp_od_clk_voltage or any register.
"""
import csv
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sensors import RUN_DIR, Sensors, kill_session  # noqa: E402

HB = os.path.join(RUN_DIR, "watchdog.hb")
ABORT = os.path.join(RUN_DIR, "abort.json")
PGIDS = os.path.join(RUN_DIR, "bench.pgids")
TOOLS = "/home/user/bc250-tools"


def find_xauthority():
    """XAUTHORITY of the running desktop session (path changes per login)."""
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid != 1000:
                continue
            env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
        except OSError:
            continue
        for e in env:
            if e.startswith(b"XAUTHORITY="):
                return e.split(b"=", 1)[1].decode()
    # No desktop login (after a one-shot reboot only the SDDM greeter runs, S42: glmark2 "Authorization required"):
    # copy the running Xorg's -auth cookie file into a user-owned 0600 file under the runtime dir.
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if cmd and cmd[0].endswith(b"Xorg") and b"-auth" in cmd:
            try:
                src = cmd[cmd.index(b"-auth") + 1].decode()
                dst = os.path.join(RUN_DIR, "xauth_user")
                os.makedirs(RUN_DIR, exist_ok=True)
                with open(src, "rb") as fi, open(dst, "wb") as fo:
                    fo.write(fi.read())
                os.chown(dst, 1000, 1000)
                os.chmod(dst, 0o600)
                return dst
            except (OSError, IndexError):
                break
    return "/home/user/.Xauthority"


USER_ENV = ["runuser", "-u", "user", "--", "env", "DISPLAY=:0", "XAUTHORITY=" + find_xauthority(),
            "XDG_RUNTIME_DIR=/run/user/1000", "HOME=/home/user"]
FIELDS = ["run_id", "fase", "parametro", "livello", "ripetizione", "ordine", "ambiente_c",
          "metrica", "valore", "valido", "note", "hash_script", "bench", "t_start", "t_end"]


def script_hash():
    h = hashlib.sha256()
    for fn in sorted(os.listdir(HERE)):
        if fn.endswith(".py"):
            with open(os.path.join(HERE, fn), "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:12]


def online_cpus():
    out = []
    for part in open("/sys/devices/system/cpu/online").read().strip().split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def cpu_order():
    """Online CPUs, one per physical core first, then the remaining SMT siblings."""
    first, rest, seen = [], [], set()
    for c in online_cpus():
        core = open(f"/sys/devices/system/cpu/cpu{c}/topology/core_id").read().strip()
        (rest if core in seen else first).append(c)
        seen.add(core)
    return first + rest


def pin(a):
    """taskset prefix: explicit args["cpus"] (e.g. "0-5"), "none" = no pinning, default = cpu_order()."""
    c = a.get("cpus")
    if c == "none":
        return []
    return ["taskset", "-c", c or cpu_list(nthr(a))]


def nthr(a):
    t = a.get("threads", 1)
    return len(online_cpus()) if t == "all" else int(t)


def cpu_list(n):
    return ",".join(str(c) for c in cpu_order()[:int(n)])


# ---------------------------------------------------------------- parsers
def parse_stressng_yaml(path):
    """Return {stressor: bogo-ops-per-second-real-time} from stress-ng --yaml output."""
    out = {}
    try:
        txt = open(path).read()
    except OSError:
        return out
    for m in re.finditer(r"stressor:\s*(\S+)(.*?)(?=\n\s*- stressor:|\Z)", txt, re.S):
        mm = re.search(r"bogo-ops-per-second-real-time:\s*([0-9.eE+-]+)", m.group(2))
        if mm:
            out[m.group(1)] = float(mm.group(1))
    return out


def p_stressng(cell, log, art):
    vals = parse_stressng_yaml(art)
    ok = bool(vals) and "FAILED" not in log and "verification failed" not in log.lower()
    return [(f"{k}_bogo_ops_s", v) for k, v in vals.items()], ok, ""


def p_openssl(cell, log, art):
    # -mr output: +F:<n>:<alg>:<v16>:<v64>:...  (bytes/s per block size)
    res = []
    for m in re.finditer(r"^\+F\d*:\d+:([^:]+):(.*)$", log, re.M):
        nums = [float(x) for x in m.group(2).split(":") if x]
        if nums:
            res.append((f"openssl_{m.group(1).replace(' ', '_')}_maxblock_MBps", nums[-1] / 1e6))
    return res, bool(res), ""


def p_glmark2(cell, log, art):
    m = re.search(r"glmark2 Score:\s*(\d+)", log)
    return ([("glmark2_score", float(m.group(1)))] if m else []), bool(m), ""


def p_vkmark(cell, log, art):
    m = re.search(r"vkmark Score:\s*(\d+)", log)
    return ([("vkmark_score", float(m.group(1)))] if m else []), bool(m), ""


def p_vkpeak(cell, log, art):
    res = []
    for m in re.finditer(r"^(fp32|fp16|fp64|int32|int16|int8|bf16)-(scalar|vec2|vec4|matrix)\s*=\s*([0-9.]+)\s*(GFLOPS|GIOPS|TFLOPS|TIOPS)",
                         log, re.M):
        v = float(m.group(3)) * (1000 if m.group(4).startswith("T") else 1)
        res.append((f"vkpeak_{m.group(1)}_{m.group(2)}_G", v))
    return res, bool(res), ""


def p_llama(cell, log, art):
    res = []
    try:
        for r in json.load(open(art)):
            tag = f"pp{r['n_prompt']}" if r.get("n_prompt") else f"tg{r['n_gen']}"
            res.append((f"llama_{tag}_tok_s", float(r["avg_ts"])))
            res.append((f"llama_{tag}_tok_s_sd", float(r["stddev_ts"])))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return res, bool(res), ""


def p_stream(cell, log, art):
    res = []
    for k in ("Copy", "Scale", "Add", "Triad"):
        m = re.search(rf"^{k}:\s+([0-9.]+)", log, re.M)
        if m:
            res.append((f"stream_{k.lower()}_MBps", float(m.group(1))))
    ok = bool(res) and "Solution Validates" in log
    return res, ok, "" if ok else "stream validation missing"


def p_sysbench(cell, log, art):
    m = re.search(r"events per second:\s*([0-9.]+)", log)
    return ([("sysbench_cpu_events_s", float(m.group(1)))] if m else []), bool(m), ""


# 7z b prints per direction "Speed Usage R/U Rating" and "Tot: Usage R/U Rating".
# Until 2026-11-07 the third Avr column (R/U = rating per 100 % CPU usage) was stored as
# 7z_compress_mips / 7z_decompress_mips (review finding T1). Those names are no longer written;
# the analysis loader re-extracts every field from runs/*.log for older sessions.
RE_7Z_AVR = re.compile(r"^Avr:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+\|\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", re.M)
RE_7Z_TOT = re.compile(r"^Tot:\s+(\d+)\s+(\d+)\s+(\d+)", re.M)


def parse_7z(log):
    res = []
    t = RE_7Z_TOT.search(log)
    if t:
        res += [("7z_total_mips", float(t.group(3))), ("7z_total_usage_pct", float(t.group(1))),
                ("7z_total_ru_mips", float(t.group(2)))]
    a = RE_7Z_AVR.search(log)
    if a:
        g = [float(x) for x in a.groups()]
        res += [("7z_compress_rating_mips", g[3]), ("7z_compress_usage_pct", g[1]), ("7z_compress_ru_mips", g[2]),
                ("7z_decompress_rating_mips", g[7]), ("7z_decompress_usage_pct", g[5]),
                ("7z_decompress_ru_mips", g[6])]
    return res, bool(t)


def p_7z(cell, log, art):
    res, ok = parse_7z(log)
    return res, ok, ""


def p_latmem(cell, log, art):
    res = []
    for m in re.finditer(r"^([0-9.]+)\s+([0-9.]+)$", log, re.M):
        res.append((f"latmem_{float(m.group(1)):g}MB_ns", float(m.group(2))))
    return res, bool(res), ""


def p_memtest(cell, log, art):
    """memtest_vulkan: PASS only with its explicit 'no any errors ... PASSed' line."""
    ok = "testing PASSed" in log and "no any errors" in log
    res = [("memtest_errors_found", 0.0 if ok else 1.0)]
    w = re.findall(r"written:\s+[0-9.]+GB\s+([0-9.]+)GB/sec\s+checked:\s+[0-9.]+GB\s+([0-9.]+)GB/sec", log)
    if w:
        res += [("memtest_write_GBps", float(w[-1][0])), ("memtest_check_GBps", float(w[-1][1]))]
    return res, ok, "" if ok else "memtest_vulkan did not report PASS"


def b_combo(cell, art):
    """Phase 4 combined CPU+GPU load: stress-ng matrixprod on all CPUs (--verify) and memtest_vulkan on the GPU,
    concurrently, for args.seconds. Both must pass (stress-ng yaml + no verification failure; memtest PASS)."""
    a = cell["args"]
    t = int(a.get("seconds", 600))
    n = nthr({"threads": a.get("threads", "all")})
    sh = (f"stress-ng --cpu {n} --cpu-method {a.get('method', 'matrixprod')} --verify --metrics-brief "
          f"--timeout {t}s --yaml {art} & S=$!; timeout -s INT {t} {TOOLS}/bin/memtest_vulkan < /dev/null; r=$?; "
          f"wait $S; s=$?; [ $r = 124 ] && r=0; echo combo_rc stress=$s memtest=$r; exit $(( r | s ))")
    return USER_ENV + ["bash", "-c", sh]


def p_combo(cell, log, art):
    r1, ok1, _ = p_stressng(cell, log, art)
    r2, ok2, _ = p_memtest(cell, log, art)
    ok = ok1 and ok2
    return r1 + r2, ok, "" if ok else f"combo failed (stress-ng ok={ok1}, memtest ok={ok2})"


def b_contend(cell, art):
    """Memory-contention experiment (2026-11-12): a foreground benchmark measured while a background load uses the
    other side of the shared GDDR6 (CPU and GPU share one memory controller on this APU).
    args: fg = stream | memtest | llama; bg = none | memtest | vkpeak | stream | cpu; seconds (memtest fg, default 60);
    model/reps (llama fg). Review 2026-11-11 I6:
      - CPU backgrounds (stream = bandwidth, cpu = stress-ng matrixprod = CPU-busy low-bandwidth control) are pinned
        to CPUs 0-13 (14 threads), leaving core 7 (CPUs 14-15) free for the host threads of memtest/llama;
      - background output goes to <art>.bg.log (evidence that it ran);
      - a memtest background must print its first 'iteration' line (allocation done) before the foreground starts
        (max 40 s), other backgrounds get a 5 s warm-up;
      - foreground STREAM runs 5 times (one STREAM run lasts ~1 s), the parser takes the median of each kernel;
      - stop: loops see a stop file; memtest gets SIGINT, then SIGKILL as fallback (B itself and its children)."""
    a = cell["args"]
    stream16 = f"env OMP_NUM_THREADS={len(online_cpus())} OMP_PROC_BIND=spread {TOOLS}/bin/stream"
    stream14 = f"taskset -c 0-13 env OMP_NUM_THREADS=14 OMP_PROC_BIND=spread {TOOLS}/bin/stream"
    stopf, bgl = art + ".stop", art + ".bg.log"
    bgsel = a.get("bg", "none")
    bg = {"none": "",
          "memtest": f"{TOOLS}/bin/memtest_vulkan < /dev/null > {bgl} 2>&1 & B=$!; ",
          "vkpeak": f"rm -f {stopf}; ( while [ ! -e {stopf} ]; do {TOOLS}/bin/vkpeak 0; done ) > {bgl} 2>&1 & B=$!; ",
          "stream": f"rm -f {stopf}; ( while [ ! -e {stopf} ]; do {stream14}; done ) > {bgl} 2>&1 & B=$!; ",
          "cpu": f"rm -f {stopf}; taskset -c 0-13 stress-ng --cpu 14 --cpu-method matrixprod --timeout 900s "
                 f"--metrics-brief > {bgl} 2>&1 & B=$!; "}[bgsel]
    warm = ("for i in $(seq 1 40); do grep -q iteration " + bgl + " 2>/dev/null && break; sleep 1; done; sleep 2; "
            if bgsel == "memtest" else ("sleep 5; " if bg else ""))
    fg = {"stream": f"for i in 1 2 3 4 5; do {stream16} || exit 1; done",
          "memtest": f"timeout -s INT {int(a.get('seconds', 60))} {TOOLS}/bin/memtest_vulkan < /dev/null; "
                     f"r=$?; [ $r = 124 ] && r=0; test $r = 0",
          "llama": f"{TOOLS}/bin/llama-bench -m {a.get('model', '')} -p 512 -n 128 -ngl 99 -r {a.get('reps', 3)} "
                   f"-o json > {art}"}[a["fg"]]
    stop = (f"touch {stopf}; kill -INT $B 2>/dev/null; pkill -INT -P $B 2>/dev/null; sleep 2; "
            f"pkill -KILL -P $B 2>/dev/null; kill -KILL $B 2>/dev/null; wait $B 2>/dev/null; rm -f {stopf}; "
            if bg else "")
    sh = f"{bg}{warm}( {fg} ); rc=$?; {stop}echo contend_rc=$rc bg={bgsel}; exit $rc"
    return USER_ENV + ["bash", "-c", sh]


def p_contend(cell, log, art):
    fg = cell["args"]["fg"]
    if fg == "stream":     # 5 STREAM runs: median per kernel, all 5 must validate
        res = []
        for k in ("Copy", "Scale", "Add", "Triad"):
            v = [float(x) for x in re.findall(rf"^{k}:\s+([0-9.]+)", log, re.M)]
            if v:
                res.append((f"stream_{k.lower()}_MBps", float(sorted(v)[len(v) // 2])))
        ok = bool(res) and log.count("Solution Validates") >= 5
        return res, ok, "" if ok else "stream validation missing (need 5 x 'Solution Validates')"
    return {"memtest": p_memtest, "llama": p_llama}[fg](cell, log, art)


def p_idle(cell, log, art):
    return [("idle_seconds", float(cell["args"].get("seconds", 60)))], True, ""


# ---------------------------------------------------------------- benches
def b_stressng(cell, art):
    a = cell["args"]
    n = nthr(a)
    cmd = ["stress-ng", f"--{a.get('stressor', 'cpu')}", str(n)]
    if a.get("method"):
        cmd += [f"--{a.get('stressor', 'cpu')}-method", a["method"]]
    cmd += a.get("extra", [])
    if a.get("cpus") != "none":
        cmd += ["--taskset", a.get("cpus") or cpu_list(n)]
    cmd += ["--verify", "--metrics-brief", "--timeout", f"{a.get('seconds', 20)}s",
            "--yaml", art]
    return cmd


def b_latmem(cell):
    """lat_mem_rd pinned on args["cpu"] (default 2). With args["bg_cpus"], STREAM runs in a loop on those
    CPUs for the whole measurement (latency under load from another CCX, review 2026-11-07 I1)."""
    a = cell["args"]
    lat = (f"taskset -c {a.get('cpu', 2)} {TOOLS}/bin/lat_mem_rd -P 1 -N 1 -t "
           f"{a.get('max_mb', 256)} {a.get('stride', 128)}")
    bg = a.get("bg_cpus")
    if not bg:
        return ["bash", "-c", lat]
    n = len(bg.split(","))
    # stop flag instead of pkill -f (the pattern would also match this bash -c command line)
    loop = (f"while [ ! -e $S ]; do env OMP_NUM_THREADS={n} OMP_PROC_BIND=spread taskset -c {bg} "
            f"{TOOLS}/bin/stream >/dev/null 2>&1; done")
    return ["bash", "-c", f"S=$(mktemp -u); ( {loop} ) & L=$!; sleep 3; {lat}; rc=$?; touch $S; "
                          f"wait $L 2>/dev/null; rm -f $S; exit $rc"]


def b_openssl(cell, art):
    a = cell["args"]
    return [*pin(a), "openssl", "speed", "-mr", "-seconds",
            str(a.get("seconds", 5)), "-multi", str(nthr(a)), "-evp", a.get("alg", "aes-256-gcm")]


def b_cyclic(cell, art):
    """cyclictest on every online CPU (FIFO 90, 1 ms) while stress-ng loads every online CPU."""
    a = cell["args"]
    d = int(a.get("seconds", 60))
    n = len(online_cpus())
    load = f"stress-ng --cpu {n} --cpu-method {a.get('method', 'matrixprod')} --timeout {d + 10}s --quiet"
    cyc = (f"cyclictest --default-system --mlockall --smp --policy=fifo --priority=90 "
           f"--interval={int(a.get('interval', 1000))} "
           f"--distance=0 --duration={d} --histogram=2000 --quiet --json={art}")
    return ["bash", "-c", f"{load} & L=$!; sleep 3; {cyc}; rc=$?; kill $L 2>/dev/null; wait $L; exit $rc"]


def p_cyclic(cell, log, art):
    try:
        d = json.load(open(art))
    except (OSError, ValueError):
        return [], False, "no cyclictest json"
    th = list(d["thread"].values())
    n = sum(t["cycles"] for t in th)
    hist = {}
    for t in th:
        for k, v in t["histogram"].items():
            hist[int(k)] = hist.get(int(k), 0) + v
    missing = n - sum(hist.values())  # samples beyond histogram range: never dropped
    def pct(q):
        c = 0
        for k in sorted(hist):
            c += hist[k]
            if c >= q * n:
                return k
        return float("inf")
    res = [("cyclic_max_us", max(t["max"] for t in th)),
           ("cyclic_avg_us", sum(t["avg"] * t["cycles"] for t in th) / n),
           ("cyclic_p99_us", pct(.99)), ("cyclic_p999_us", pct(.999)), ("cyclic_overflow", missing)]
    return res, True, ""


BENCHES = {
    "stressng": (b_stressng, p_stressng, 120),
    "openssl": (b_openssl, p_openssl, 240),
    "glmark2": (lambda c, a: USER_ENV + ["glmark2", "--off-screen", "-s", c["args"].get("size", "1920x1080")],
                p_glmark2, 900),
    "vkmark": (lambda c, a: USER_ENV + ["vkmark", "--winsys", c["args"].get("winsys", "headless"),
                                         "-s", c["args"].get("size", "1920x1080")], p_vkmark, 900),
    "vkpeak": (lambda c, a: USER_ENV + [f"{TOOLS}/bin/vkpeak", "0"], p_vkpeak, 900),
    "llama": (lambda c, a: USER_ENV + [f"{TOOLS}/bin/{c['args'].get('bin', 'llama-bench')}", "-m", c["args"]["model"],
                                        "-p", "512", "-n", "128", "-ngl", "99", "-r", str(c["args"].get("reps", 5)),
                                        *[str(x) for x in c["args"].get("extra", [])],   # e.g. ["-fa", "on"] (F8)
                                        "-o", "json"], p_llama, 1800),
    "stream": (lambda c, a: ["env", f"OMP_NUM_THREADS={nthr(c['args'])}", "OMP_PROC_BIND=spread",
                             *pin(c["args"]), f"{TOOLS}/bin/stream"],
               p_stream, 600),
    "sysbench": (lambda c, a: [*pin(c["args"]), f"{TOOLS}/bin/sysbench",
                               "cpu", f"--threads={nthr(c['args'])}", f"--time={c['args'].get('seconds', 20)}",
                               f"--cpu-max-prime={c['args'].get('prime', 20000)}", "run"], p_sysbench, 120),
    "7z": (lambda c, a: [*pin(c["args"]), f"{TOOLS}/bin/7zz", "b",
                         f"-mmt{nthr(c['args'])}"], p_7z, 900),
    "latmem": (lambda c, a: b_latmem(c), p_latmem, 900),
    "idle": (lambda c, a: ["sleep", str(c["args"].get("seconds", 60))], p_idle, 4000),
    "cyclic": (b_cyclic, p_cyclic, 300),
    # SIGINT is memtest_vulkan's normal stop; timeout(1) then returns 124, mapped to 0 (verdict comes from the log).
    "combo": (b_combo, p_combo, 900),
    "contend": (b_contend, p_contend, 900),
    "memtest": (lambda c, a: USER_ENV + ["bash", "-c", f"timeout -s INT {int(c['args'].get('seconds', 120))} "
                                         f"{TOOLS}/bin/memtest_vulkan < /dev/null; r=$?; [ $r = 124 ] && exit 0; exit $r"],
                p_memtest, 900),
}


# ---------------------------------------------------------------- conditions
def sh(cmd):
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=60)
    return r.returncode, (r.stdout + r.stderr).strip()


class Conditions:
    """Plan-level OS conditions: apply -> readback(expect) before a cell, restore when leaving.

    plan["conditions"] = {name: {"apply": [...], "restore": [...], "readback": "cmd", "expect": "substr"}}
    The "base" condition (no-op) is implicit. Every transition is logged with its readback.
    """

    def __init__(self, plan, logpath):
        self.defs = plan.get("conditions", {})
        self.cur = "base"
        self.log = open(logpath, "a")

    def _rb(self, name):
        d = self.defs.get(name, {})
        if not d.get("readback"):
            return True, ""
        _, out = sh(d["readback"])
        return d.get("expect", "") in out, out

    def switch(self, name):
        if name == self.cur:
            ok, out = self._rb(name)
            return ok, out
        self.restore()
        for c in self.defs.get(name, {}).get("apply", []):
            rc, out = sh(c)
            self.log.write(f"{time.strftime('%H:%M:%S')} apply[{name}] rc={rc} {c} :: {out[:200]}\n")
        time.sleep(self.defs.get(name, {}).get("settle_s", 2))
        self.cur = name
        ok, out = self._rb(name)
        self.log.write(f"{time.strftime('%H:%M:%S')} readback[{name}] ok={ok} :: {out[:300]}\n")
        self.log.flush()
        return ok, out

    def restore(self):
        if self.cur == "base":
            return
        for c in self.defs.get(self.cur, {}).get("restore", []):
            rc, out = sh(c)
            self.log.write(f"{time.strftime('%H:%M:%S')} restore[{self.cur}] rc={rc} {c} :: {out[:200]}\n")
        base_rb = self.defs.get("base", {}).get("readback")
        if base_rb:
            _, out = sh(base_rb)
            self.log.write(f"{time.strftime('%H:%M:%S')} readback[base] :: {out[:300]}\n")
        self.log.flush()
        self.cur = "base"


# ---------------------------------------------------------------- safety helpers
def hb_fresh():
    try:
        return time.time() - json.load(open(HB))["t_unix"] < 2.0
    except (OSError, ValueError, KeyError):
        return False


def aborted():
    return os.path.exists(ABORT)


def cooldown(sens, limits, log):
    t0 = time.time()
    time.sleep(limits.get("min_s", 15))
    while time.time() - t0 < limits.get("max_wait_s", 900):
        if aborted() or not hb_fresh():
            return False
        v = sens.read(["tctl_c", "gpu_edge_c"])
        if (v.get("tctl_c") or 99) <= limits.get("tctl_c", 45) and (v.get("gpu_edge_c") or 99) <= limits.get("gpu_c", 45):
            return True
        time.sleep(2)
    log.write("cooldown timeout; continuing (start temperatures recorded in timeseries)\n")
    return True


def platform_check(exp):
    """Abort if the memory configuration differs from the plan (review 2026-11-08 C1: the UMA split reverted to the
    BIOS default after a power cycle without anyone noticing). exp: {"vram_mib": N, "nproc": N} (keys optional)."""
    got = {}
    for d in os.listdir("/sys/class/drm"):
        f = f"/sys/class/drm/{d}/device/mem_info_vram_total"
        if re.fullmatch(r"card\d+", d) and os.path.exists(f):
            got["vram_mib"] = int(open(f).read()) // 1048576
    got["nproc"] = len(online_cpus())
    got["memtotal_kib"] = int(re.search(r"MemTotal:\s+(\d+)", open("/proc/meminfo").read())[1])
    bad = {k: (v, got.get(k)) for k, v in exp.items() if k in ("vram_mib", "nproc") and got.get(k) != v}
    return got, bad


def main():
    plan = json.load(open(sys.argv[1]))
    sess = sys.argv[2]
    os.makedirs(os.path.join(sess, "runs"), exist_ok=True)
    if plan.get("platform"):
        got, bad = platform_check(plan["platform"])
        json.dump({"expected": plan["platform"], "found": got}, open(os.path.join(sess, "platform.json"), "w"))
        if bad:
            sys.exit(f"platform mismatch (expected, found): {bad} -> not starting")
    res_path = os.path.join(sess, "results.csv")
    new = not os.path.exists(res_path) or os.path.getsize(res_path) == 0
    sh_hash = script_hash()
    sens = Sensors()
    status_path = os.path.join(sess, "runner_status.json")
    done = set()
    if not new:
        with open(res_path) as f:
            done = {r["run_id"] for r in csv.DictReader(f)}
    conds = Conditions(plan, os.path.join(sess, "conditions.log"))
    # systemctl stop sends SIGTERM: turn it into SystemExit so `finally` restores the OS condition.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        run_cells(plan, sess, res_path, new, sh_hash, sens, status_path, done, conds)
    finally:
        # A stopped runner must not leave its benchmark running (2026-11-13: an S77 vkmark survived
        # `systemctl stop bc250-runner` in its own session and overlapped the next test).
        try:
            pg = int(open(PGIDS).read().strip() or 0)
        except (OSError, ValueError):
            pg = 0
        if pg:
            kill_session(pg, signal.SIGTERM)
            time.sleep(2)
            kill_session(pg, signal.SIGKILL)
            open(PGIDS, "w").close()
        # Persist everything written so far before touching the SMU (RCA 2026-11-13: the abort note and the
        # last rows of S69/S74 were lost with the page cache when the SoC died during/after the restore).
        os.sync()
        conds.restore()
        os.sync()


def _memtest_error(path):
    try:
        with open(path, errors="replace") as f:
            return "Error found" in f.read()
    except OSError:
        return False


def execute(cell, sess, fase, order, ambiente, sh, w, cok=True):
    """Run one cell under watchdog supervision, append its rows to writer w. Returns (valid, metrics, note)."""
    rid = cell["run_id"]
    build, parse, timeout = BENCHES[cell["bench"]]
    if "seconds" in cell["args"]:
        # outer guard must exceed the requested duration for every bench (S10: memtest 900 s vs 900 s guard
        # raced -> false fail; S33: stress-ng 600 s soak killed by the fixed 120 s stressng guard)
        # openssl speed -seconds N runs 6 block sizes (~6*N s) (review S33 M1)
        mult = 6 if cell["bench"] == "openssl" else 1
        timeout = max(timeout, mult * int(cell["args"]["seconds"]) + 120)
    art = os.path.join(sess, "runs", rid + ".art")
    cmd = build(cell, art)
    if cell["bench"] in ("vkpeak", "llama", "glmark2", "vkmark", "combo", "contend"):   # combo: S55a yaml not writable
        open(art, "w").close()
        os.chown(art, 1000, 1000)
        os.chown(os.path.join(sess, "runs"), 1000, 1000)
    run_log = os.path.join(sess, "runs", rid + ".log")
    t_start = time.time()
    note = ""
    with open(run_log, "w") as lf:
        lf.write("# " + " ".join(cmd) + "\n")
        lf.flush()
        p = subprocess.Popen(cmd, stdout=lf if cell["bench"] != "llama" else open(art, "w"),
                             stderr=lf, start_new_session=True, cwd=TOOLS if os.path.isdir(TOOLS) else "/")
        with open(PGIDS, "w") as pf:
            pf.write(str(p.pid))
        while p.poll() is None:
            if aborted():
                note = "watchdog abort: " + open(ABORT).read()[:200]
                break
            if not hb_fresh():
                note = "watchdog heartbeat lost"
                kill_session(p.pid, 9)
                break
            if cell["bench"] in ("memtest", "combo") and _memtest_error(run_log):
                # stop at the first detected error: S10 1500@693 mV showed errors ~1 min before a full hang
                note = "memtest error (early stop)"
                kill_session(p.pid, 9)
                break
            if time.time() - t_start > timeout:
                note = "timeout"
                kill_session(p.pid, 9)
                break
            time.sleep(0.5)
        try:
            rc = p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            kill_session(p.pid, 9)
            rc = p.wait()
    open(PGIDS, "w").close()
    t_end = time.time()
    logtxt = open(run_log, errors="replace").read()
    metrics, ok, pnote = parse(cell, logtxt, art)
    if not cok:
        note = (note + "; " if note else "") + f"condition readback mismatch ({cell.get('cond')})"
    valid = ok and rc == 0 and not note
    note = "; ".join(x for x in (note, pnote, f"rc={rc}" if rc else "") if x)
    if not metrics:
        metrics = [("no_metric", float("nan"))]
    for m, v in metrics:
        w.writerow({"run_id": rid, "fase": fase, "parametro": cell["parametro"],
                    "livello": cell["livello"], "ripetizione": cell["rep"], "ordine": order,
                    "ambiente_c": ambiente, "metrica": m, "valore": v,
                    "valido": str(valid).lower(), "note": note, "hash_script": sh,
                    "bench": cell["bench"], "t_start": round(t_start, 3), "t_end": round(t_end, 3)})
    return valid, metrics, note


def run_cells(plan, sess, res_path, new, sh, sens, status_path, done, conds):
    with open(res_path, "a", newline="") as rf, open(os.path.join(sess, "runner.log"), "a") as log:
        w = csv.DictWriter(rf, fieldnames=FIELDS)
        if new:
            w.writeheader()
            rf.flush()
        for i, cell in enumerate(plan["cells"]):
            rid = cell["run_id"]
            if rid in done:
                continue
            json.dump({"t": time.time(), "index": i, "n": len(plan["cells"]), "run_id": rid}, open(status_path, "w"))
            if aborted():
                log.write(f"{rid}: session stopped, abort latched\n")
                break
            if not hb_fresh():
                log.write(f"{rid}: watchdog heartbeat stale -> stop session\n")
                break
            # switch + readback BEFORE the cooldown (review S33 C1): a readback under load must not
            # heat the run that follows, so the thermal gate applies to the run itself
            cok, cout = conds.switch(cell.get("cond", "base"))
            if not cok:
                log.write(f"{rid}: condition {cell.get('cond')} readback mismatch: {cout[:200]}\n")
            if not cooldown(sens, plan.get("cooldown", {}), log):
                log.write(f"{rid}: abort/heartbeat lost during cooldown -> stop\n")
                break
            valid, metrics, note = execute(cell, sess, plan["fase"], i, plan.get("ambiente_c", ""), sh, w, cok)
            rf.flush()
            log.write(f"{time.strftime('%H:%M:%S')} {rid} {cell['bench']} {cell['parametro']}={cell['livello']} "
                      f"valid={valid} {note}\n")
            log.flush()
            os.fsync(rf.fileno())       # one fsync per run: the abort note must survive a dying SoC (RCA 13/11)
            os.fsync(log.fileno())
            if aborted():
                break
        with open(status_path, "w") as sf:
            json.dump({"t": time.time(), "finished": True, "aborted": aborted()}, sf)
            sf.flush()
            os.fsync(sf.fileno())


if __name__ == "__main__":
    main()
