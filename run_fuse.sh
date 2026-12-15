#!/usr/bin/env bash
# Rebuild the final submission from saved rankings (no GPU, under a minute). Unpack intermediate.zip (link in
# README.md) in the repository root first: it holds the rankings of the six rerankers (test .csv and validation
# .npz) and the propagated list (prop_lam2.csv), which run_all.sh writes to outputs/.
# Usage: bash run_fuse.sh   (PYTHON=/path/to/python)
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}

"$PYTHON" src/ensemble.py --runs rerank_st3_debL rerank_st3_debL_full rerank_st3_deb_full rerank_st3_l512_full rerank_st3_deb rerank_st3_l512 \
  --weights 0.25 0.25 0.125 0.125 0.125 0.125 --name ensemble6
"$PYTHON" src/propagate.py --fuse_only --lam 2 --w 0.5 --base_test ensemble6
cp outputs/ensemble6_prop_lam2_w0.5.csv 2021270653_final.csv
echo "final submission: 2021270653_final.csv"
