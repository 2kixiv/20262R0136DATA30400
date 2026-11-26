#!/usr/bin/env bash
# Reproduce every result: BM25 -> zero-shot BERT -> fine-tuned BERT (LTR) -> hybrid -> cross-encoder rerank.
# Usage: bash run.sh            (PYTHON=/path/to/python bash run.sh to pick an interpreter)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
FINAL=${FINAL:-dense_ft}   # which outputs/<name>.csv becomes the Kaggle file
export TOKENIZERS_PARALLELISM=false
# On SageMaker only /home/ec2-user/SageMaker survives a stop, so keep the HF cache there.
if [ -d /home/ec2-user/SageMaker ]; then export HF_HOME=/home/ec2-user/SageMaker/hf; fi

"$PYTHON" -m pip install -q -r requirements.txt

"$PYTHON" bm25.py
"$PYTHON" dense.py --model google-bert/bert-base-uncased --name dense_zeroshot
"$PYTHON" finetune.py --out outputs/bert_ft
"$PYTHON" dense.py --model outputs/bert_ft --name dense_ft
"$PYTHON" hybrid.py --model outputs/bert_ft --name hybrid
"$PYTHON" rerank.py --cands outputs/hybrid_cands.npz --name rerank

cp "outputs/${FINAL}.csv" 2021270653_final.csv
echo "Final submission: 2021270653_final.csv (from outputs/${FINAL}.csv)"
cat outputs/val_results.tsv
