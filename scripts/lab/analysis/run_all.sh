#!/usr/bin/env bash
# Regenerate every processed table and figure of the atlas from data/raw (reproducibility check).
# Usage: scripts/lab/analysis/run_all.sh [PYTHON=.venv/bin/python]
# Each line is the exact invocation behind a figure/table cited in paper/atlas/bc250_atlas.md.
set -u
cd "$(dirname "$0")/../../.."
PY=${1:-.venv/bin/python}
A=scripts/lab/analysis
fail=0
run() {
  local log; log=$(mktemp)
  if "$PY" "$A/$1" "${@:2}" >"$log" 2>&1; then echo "ok    $*"; else echo "FAIL  $*"; tail -5 "$log"; fail=$((fail + 1)); fi
  rm -f "$log"
}
run f0_noise.py S01-F0-noise
run f1_baseline.py community=S02-F1c+S04-F1c-lat factory=S03-F1f+S05-F1f-lat
run f2a_os.py S07-F2a-os
run f2b_vf_map.py
run f2b_boot.py F2d_preempt base S15-F2d-preempt
run f2b_boot.py F2e_mitigations A S16-F2e-A1 S17-F2e-mitoff S18-F2e-A2 --pool A=A1,A2 --pair A1:A2
run f2b_boot.py F2f_kernel A S18-F2e-A2 S19-F2f-cachy S20-F2f-A2 --relabel S18-F2e-A2=A1 --pool A=A1,A2 --pair A1:A2
run cyclic_modes.py
run f2g_topo.py S21-F2g-topo
run f2h_diag.py S22-F2h-diag
run f2h_trace.py S23-F2h-trace S22-F2h-diag
run f2i_scx.py S24-F2i-scxperf
run f2j_uv.py S25-F2j-cpuuv
run f2j_uvmeas.py S27-F2j-uvmeas
run f2j_ocmap.py S25-F2j-cpuuv S28-F2j-cpuoc,S29-F2j-cpuoc,S30-F2j-cpuoc
run f2j_cpumeas.py S33-F2j-cpumeas
run f2h_trace2.py S34-F2h-trace2
run f2i_scx2.py S35-F2i-scx2
run f2j_cpusoak.py S36-F2j-cpusoak
run f2k_8cbase.py S39-F2k-8cbase
run f2j_cpusoak.py S39-F2k-8cbase F2k_cpusoak_S39 F2j_cpusoak
run f3_gpu8g.py S42-F3-gpu8g
run f2h_govpin.py S43-F2h-govpin S43b-F2h-govslack1
run f2k_8cuv.py S45-F2k-8cuvmeas
run f2j_cpusoak.py S45-F2k-8cuvmeas F2k_cpusoak_S45 F2j_cpusoak
run f3_profiles.py S46-F3-profiles
run f2k_streamccx.py S49-F2k-streamccx
run f1b_baselines8g.py S50-F1b-baselines8g
run f1c_xsession.py S51a-F1c-xs-greeter S51b-F1c-xs-desktop
run f4_combo.py S55a-F4-comboprequal F4_comboprequal
run f4_combo.py S55-F4-combo F4_combo
run f4_combo.py S59-F4-comboprequal-oc F4_comboprequal_oc 80 75
run f4_combo.py S65-F4-combo3600-oc F4_combo3600_oc 80 75
run f4_combo.py S65-F4-combo3600-oc,S66-F4-combo3600-uv F4_combo3600_max 80 75
run f8_llama_sw.py
run f9_burns.py
run f10_gfxqual.py
run f11_hangs.py
run f12_furmark.py
run f2g_gpu_hi.py
F5_PROFILE="3700 -30 2200 975" run f5_best.py S60-F5-best
run f6_contend.py S62-F6-contend
run f7_gpusweep.py S63-F7-gpusweep
run f2k_thermal.py S61-F2k-thermenv 78 80
run llama_phase_power.py S42-F3-gpu8g S46-F3-profiles S50-F1b-baselines8g
run f13_crossboot.py
run f14_review_figs.py
run check_numbers.py
run campaign_hours.py
run session_registry.py
echo "failures: $fail"
exit $fail
