# BC-250 study

Measurements on one AMD BC-250 board (cut-down PS5 APU, Zen 2 + RDNA2, 16 GB GDDR6) under Arch Linux, from the factory state to the limits of a fixed safety envelope.

- **Read the study:** <https://kerneltainted.github.io/BC-250-study/>
- **PDF:** [short paper](https://kerneltainted.github.io/BC-250-study/pdf/BC250_short.pdf) · [full paper](https://kerneltainted.github.io/BC-250-study/pdf/BC250_full.pdf)
- **Raw data:** [releases](https://github.com/kerneltainted/BC-250-study/releases), described in [DATA.md](DATA.md)

## Main results

Medians of n = 10 runs against the community setup (24 CUs, up to 1850 MHz).

| Configuration | vkpeak fp32 | LLM prompt (pp512) | LLM generation (tg128) | Package power, LLM |
|---|---|---|---|---|
| Community setup | 5440 GFLOPS | 467.6 tok/s | 55.36 tok/s | 115.1 W |
| Efficient, 40 CUs, 1500 MHz | +34.6 % | +31.4 % | +25.6 % | 90.3 W |
| **Balanced**, 40 CUs, 1850 MHz | +65.0 % | +59.8 % | +39.1 % | 117.9 W |
| Explored limit, 40 CUs, 2200 MHz | +96.6 % | +87.5 % | +45.9 % | 154.6 W |

Power is the SMU's own estimate, not checked against a wall meter. The explored limit is not a suggestion: it hung the board in 2 of 27 vkmark runs.

## Before you copy a setting

The voltages belong to one board. Failures at the edge are total hangs that need a power cycle. Search for the voltages of your own board with the procedure in [section 14.7](https://kerneltainted.github.io/BC-250-study/#sec-14-7).

## Contents

| Path | Content |
|---|---|
| `config/` | `gpu.toml` and `cpu.conf` of the four configurations |
| `guide/` | commands of the configuration guide, in order; read section 14 first, do not run them blindly |
| `scripts/target/` | harness that runs on the board: `runner.py`, `collector.py`, `watchdog.py`, `gpu_state.py`, `cpu_smu.py`, `profile.sh` |
| `scripts/lab/` | plan generator, remote control, and `analysis/` for every table and figure |
| `LICENSE`, `PRIVACY.md` | MIT licence; what was redacted |

The commands in `guide/` are the equivalents of what the harness did, written for the public community tools. They were not run on the board in exactly that form. The harness uses fixed paths such as `/home/user/bc250-atlas`: adapt them. It writes to the SMU, so keep the watchdog running.

## Reproduce the tables and figures

Extract the four release archives in the same place, enter `bc250-atlas-data/`, then:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/lab/analysis/run_all.sh
```

## Results from other boards

One board is not a population. If you replicate a configuration, open an issue with the output of `scripts/target/env_collect.py`, your voltages and your results. Check the output for personal data first.

## Third-party tools

The community tools are separate projects and are not included: [GPU governor](https://github.com/filippor/cyan-skillfish-governor), [CU manager](https://github.com/WinnieLV/bc250-cu-live-manager), [SMU overclock](https://github.com/bc250-collective/bc250_smu_oc), [core unlock](https://github.com/rw-r-r-0644/bc250-core-unlock), [ACPI tables](https://github.com/bc250-collective/bc250-acpi-fix).

The harness, the analysis and the text were written with Claude, an AI model by Anthropic.
