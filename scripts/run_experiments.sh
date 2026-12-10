#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
experiment_output="${1:-results/final}"
mkdir -p "$experiment_output"
experiment_status=0
.venv/bin/python -m newton_demo.validation --device cpu --output "$experiment_output/validation" || experiment_status=1
.venv/bin/python -m newton_demo.benchmark --task ur10 --device cpu --output "$experiment_output/ur10_cpu" || experiment_status=1
.venv/bin/python -m newton_demo.benchmark --task ur10 --device cuda:0 --output "$experiment_output/ur10_cuda" || experiment_status=1
.venv/bin/python -m newton_demo.benchmark --task cable --device cuda:0 --output "$experiment_output/cable_cuda" || experiment_status=1
.venv/bin/python -m newton_demo.plot --input "$experiment_output" || experiment_status=1
.venv/bin/python -m pytest -q || experiment_status=1
exit "$experiment_status"
