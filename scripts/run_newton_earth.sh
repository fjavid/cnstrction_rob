#!/usr/bin/env bash
# Run from the repository root. GPU stages are deliberately sequential.
set -euo pipefail
PY=.venv/bin/python
OUT=results/newton_earth
mkdir -p "$OUT"
"$PY" -m newton_demo.newton_earth.rollout --device cuda:0 --world-count 1
"$PY" -m newton_demo.newton_earth.benchmark --device cuda:0
"$PY" -m newton_demo.newton_earth.dataset --samples 32 --world-count 32 --seed 42 --output "$OUT/pilot"
"$PY" -m newton_demo.newton_earth.dataset --samples 128 --world-count 32 --seed 43 --pilot "$OUT/pilot"
"$PY" -m newton_demo.newton_earth.surrogate --train
"$PY" -m newton_demo.newton_earth.optimize --method cem
"$PY" -m newton_demo.newton_earth.optimize --method fd
"$PY" -m newton_demo.newton_earth.optimize --method surrogate
"$PY" -m newton_demo.newton_earth.validate
"$PY" -m newton_demo.newton_earth.plots
"$PY" -m newton_demo.newton_earth.plots --benchmark "$OUT/benchmark"
"$PY" -m newton_demo.newton_earth.plots --optimization "$OUT/optimization"
"$PY" -m newton_demo.newton_earth.plots --input "$OUT/optimization/surrogate/best"
"$PY" -m pytest -q
