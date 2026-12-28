#!/usr/bin/env python3
"""Generate a randomized run plan with interleaved stock controls.

Usage: make_plan.py SPEC_JSON OUT_JSON
SPEC: {"fase":..., "seed":..., "reps":10, "ambiente_c":17, "cooldown":{...},
       "control": {cell} | null, "control_every": 5,
       "cells": [{"id":"cpu-mp-12", "bench":"stressng", "parametro":..., "livello":..., "args":{...}}]}
Each cell is expanded to `reps` repetitions; the full list is shuffled with the seed;
a control cell is inserted every `control_every` runs (drift between sessions).
"""
import json
import random
import sys


def main():
    spec = json.load(open(sys.argv[1]))
    rng = random.Random(spec["seed"])
    runs = []
    for c in spec["cells"]:
        for r in range(1, c.get("reps", spec["reps"]) + 1):
            runs.append({**{k: v for k, v in c.items() if k not in ("id", "reps")},
                         "run_id": f"{spec['fase']}-{c['id']}-r{r:02d}", "rep": r})
    rng.shuffle(runs)
    out, k = [], 0
    ctrl = spec.get("control")
    every = spec.get("control_every", 5)
    for i, run in enumerate(runs):
        if ctrl and i % every == 0:
            k += 1
            out.append({**{kk: v for kk, v in ctrl.items() if kk != "id"},
                        "run_id": f"{spec['fase']}-{ctrl['id']}-c{k:02d}", "rep": k})
        out.append(run)
    plan = {"fase": spec["fase"], "seed": spec["seed"], "ambiente_c": spec.get("ambiente_c"),
            "cooldown": spec.get("cooldown", {}), "condition": spec.get("condition", ""),
            "conditions": spec.get("conditions", {}), "platform": spec.get("platform", {}), "cells": out}
    json.dump(plan, open(sys.argv[2], "w"), indent=1)
    print(f"{len(out)} runs ({len(runs)} + {k} controls) -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
