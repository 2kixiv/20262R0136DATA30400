#!/usr/bin/env bash
# Entire pipeline, from the provided data to the final submission 2021270653_final.csv.
# Each script needs the outputs of the ones before it. Usage: bash run_all.sh   (PYTHON=/path/to/python)
# To rebuild only the final fusion from the saved rankings, see run_fuse.sh.
set -euo pipefail
cd "$(dirname "$0")"

bash scripts/run.sh             # 18k split: BM25, bi-encoder, hybrid, self-training, BERT and DeBERTa-v3-base rerankers
bash scripts/run_full.sh        # the same two rerankers on all 20,000 training instances
bash scripts/run_large.sh       # DeBERTa-v3-large reranker, 18k split
bash scripts/run_large_full.sh  # DeBERTa-v3-large reranker on all 20,000 instances, then the 6-run ensemble
bash scripts/run_prop.sh        # feature propagation, then the final submission
