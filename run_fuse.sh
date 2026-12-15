#!/usr/bin/env bash
# Rebuild the submitted file, 2021270653_final.csv, from the saved rankings in rankings/ and check that it is identical.
# Needs only Python 3 (no packages, no GPU, no data files) and takes a few seconds. rankings/ holds the test
# rankings of the six cross-encoders and of feature propagation, as written to outputs/ by the training pipeline.
# Usage: bash run_fuse.sh   (PYTHON=/path/to/python)
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-$(command -v python3 || command -v python)}

"$PYTHON" src/fuse.py
