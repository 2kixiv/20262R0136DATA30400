#!/usr/bin/env bash
# Larger cross-encoder: the rerank_st3_deb recipe with a DeBERTa-v3-large backbone. The base -> large swap is
# the same kind of change as BERT -> DeBERTa-v3-base, our largest gain so far. DeBERTa-v3-large is pre-trained on
# the same 160GB of general text as the base model (DeBERTaV3 paper, Sec. 4.1), with no Amazon fine-tuning.
# It is trained on the 18,000-query training split, so validation stays held out and decides whether it is used:
# test predictions are made only if its validation Recall@10 reaches GATE (base model: 0.6800).
# lr 1e-5 instead of 2e-5 (larger models are less stable at the base learning rate); warmup and schedule unchanged.
# It reranks the 512/256-token stage-1 candidates of run_len.sh (rebuilt if missing); CANDS picks others.
# Result (RTX 4090, about 9.7 h with run_len.sh): validation Recall@10 0.7220 (base 0.6800).
# Final submission: if run_full.sh has run, the large model is fused with the four base rerankers (18k and full
# DeBERTa-v3-base and BERT-512). The large weight was swept on validation against the 18k pair (the full models
# have seen validation): w = 0.0 0.6935, 0.5 0.7240, 0.8 0.7305 (best), 1.0 0.7220. Kaggle: w 0.8 0.77036,
# w 0.5 0.77258 (previous final 0.74911), so w = 0.5 with 0.125 for each base reranker.
# Needs outputs/pseudo2.json (run.sh).
# Usage: bash scripts/run.sh && bash scripts/run_full.sh && bash scripts/run_large.sh      (PYTHON=/path/to/python GATE=0.67 CANDS=...)
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-$(command -v python || command -v python3)}
GATE=${GATE:-0.67}
CANDS=${CANDS:-outputs/hybrid_st3_len512_256_cands.npz}
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
test -f outputs/pseudo2.json || { echo "run run.sh first (outputs/pseudo2.json)"; exit 1; }

if [ ! -f "$CANDS" ]; then
  PYTHON="$PYTHON" bash scripts/run_len.sh
fi

LARGE="--cands $CANDS --max_len 512 --name rerank_st3_debL --infer_bs 32"
# 1) train + validation only
"$PYTHON" src/rerank.py --model microsoft/deberta-v3-large $LARGE --neg_depth 50 --pseudo outputs/pseudo2.json \
  --lr 1e-5 --out outputs/reranker_st3_debL --grad_ckpt --skip_test
VAL=$("$PYTHON" -c "
import numpy as np
from common import load_data, recall_at_k
catalog, _, val, _ = load_data()
ids = np.array([c['item_id'] for c in catalog])
final = np.load('outputs/rerank_st3_debL_val.npz')['final']
print(f\"{recall_at_k(ids[final].tolist(), [x['item_id'] for x in val]):.4f}\")")
echo "DeBERTa-v3-large validation Recall@10 = $VAL (gate $GATE)"
# 2) test predictions with the saved model, only if validation passes the gate
if "$PYTHON" -c "import sys; sys.exit(0 if $VAL >= $GATE else 1)"; then
  "$PYTHON" src/rerank.py --skip_train --model outputs/reranker_st3_debL $LARGE
  echo "Test predictions: outputs/rerank_st3_debL.csv"
  if [ -f outputs/rerank_st3_deb_full.csv ] && [ -f outputs/rerank_st3_l512_full.csv ]; then
    # validation score printed here is not held out (the full models have seen validation)
    "$PYTHON" src/ensemble.py --runs rerank_st3_debL rerank_st3_deb_full rerank_st3_l512_full rerank_st3_deb rerank_st3_l512 \
      --weights 0.5 0.125 0.125 0.125 0.125 --name ensemble5_L05
    cp outputs/ensemble5_L05.csv 2021270653_final.csv
    echo "Final submission: 2021270653_final.csv (from outputs/ensemble5_L05.csv)"
  else
    echo "run_full.sh outputs missing: final submission not changed"
  fi
else
  echo "Below the gate: no test predictions"
fi
