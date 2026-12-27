#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .tools/venv/bin/python ]]; then PYTHON=.tools/venv/bin/python; else PYTHON=python3; fi
fi
"$PYTHON" src/experiments.py --seeds 5 --reps 40 2>&1 | tee results/run.log
rm -f results/model_ihdp_0_familial.pt results/model_diabetes_0_familial.pt
"$PYTHON" src/summarize.py
node scripts/compile.js
node tests/contract.test.js
"$PYTHON" -m unittest tests/test_analysis.py -v
"$PYTHON" src/figures.py
"$PYTHON" src/tables.py
"$PYTHON" scripts/sync_tables.py
bash scripts/build_paper.sh
