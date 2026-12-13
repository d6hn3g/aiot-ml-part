#!/usr/bin/env zsh
set -e
cd /mnt/e/dgh6305/hcmut/hcmut-ce/ce-project/ml_src/ml
./.venv/bin/python -m pytest tests/test_simulation_schema.py -q
