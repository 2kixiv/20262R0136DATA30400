#!/usr/bin/env bash
# Larger cross-encoder: the rerank_st3_deb recipe with a DeBERTa-v3-large backbone. The base -> large swap is
# the same kind of change as BERT -> DeBERTa-v3-base, our largest gain so far. DeBERTa-v3-large is pre-trained on
# the same 160GB of general text as the base model (DeBERTaV3 paper, Sec. 4.1), with no Amazon fine-tuning.
# It is trained on the 18,000-query training split, so validation stays held out and decides whether it is used:
# test predictions are made only if its validation Recall@10 reaches GATE (base model: 0.6800).
# lr 1e-5 instead of 2e-5 (larger models are less stable at the base learning rate); warmup and schedule unchanged.
# Needs outputs/pseudo2.json (run.sh). Rebuilds stage 1 (bert_ft -> hybrid -> bert_ft_st3 -> hybrid_st3) if missing.
# CANDS picks other stage-1 candidates, e.g. CANDS=outputs/hybrid_st3_len512_256_cands.npz from run_len.sh.
# Usage: bash run_large.sh      (PYTHON=/path/to/python GATE=0.67 CANDS=... bash run_large.sh)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
GATE=${GATE:-0.67}
CANDS=${CANDS:-outputs/hybrid_st3_cands.npz}
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
test -f outputs/pseudo2.json || { echo "run run.sh first (outputs/pseudo2.json)"; exit 1; }

if [ ! -f "$CANDS" ]; then
  "$PYTHON" finetune.py --out outputs/bert_ft
  "$PYTHON" hybrid.py --model outputs/bert_ft --name hybrid
  "$PYTHON" finetune.py --epochs 4 --hard_negs 1 --cands outputs/hybrid_cands.npz --pseudo outputs/pseudo2.json --out outputs/bert_ft_st3
  "$PYTHON" hybrid.py --model outputs/bert_ft_st3 --name hybrid_st3
fi

LARGE="--cands $CANDS --max_len 512 --name rerank_st3_debL --infer_bs 32"
# 1) train + validation only
"$PYTHON" rerank.py --model microsoft/deberta-v3-large $LARGE --neg_depth 50 --pseudo outputs/pseudo2.json \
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
  "$PYTHON" rerank.py --skip_train --model outputs/reranker_st3_debL $LARGE
  echo "Test predictions: outputs/rerank_st3_debL.csv"
else
  echo "Below the gate: no test predictions"
fi
