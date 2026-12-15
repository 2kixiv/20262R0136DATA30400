#!/usr/bin/env bash
# DeBERTa-v3-large reranker retrained on all 20,000 training instances (FULL_TRAIN=1, validation included), the
# same step run_full.sh took for the base rerankers (Kaggle: 18k pair 0.7356 -> full pair 0.7408 -> both 0.7491).
# Stage 1 is the run_full.sh one (512/256-token bi-encoder on all 20,000 instances, alpha 0.3 then 0.2); it is
# rebuilt if missing. Recipe and beta are fixed to the 18k large run (run_large.sh: lr 1e-5, beta 0.9), since
# validation is no longer held out; its validation score printed here is not held out either.
# Needs outputs/pseudo2.json (run.sh) and the run.sh/run_full.sh/run_large.sh reranker outputs for the final ensemble6.
# Usage: bash scripts/run_large_full.sh      (PYTHON=/path/to/python)
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-$(command -v python || command -v python3)}
export DOC_LEN=${DOC_LEN:-512} REV_LEN=${REV_LEN:-256}
export TOKENIZERS_PARALLELISM=false FULL_TRAIN=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
test -f outputs/pseudo2.json || { echo "run run.sh first (outputs/pseudo2.json)"; exit 1; }
CANDS=outputs/hybrid_st3_full_cands.npz

if [ ! -f "$CANDS" ]; then
  "$PYTHON" src/finetune.py --grad_ckpt --out outputs/bert_ft_full
  "$PYTHON" src/hybrid.py --model outputs/bert_ft_full --name hybrid_full --alpha 0.3
  "$PYTHON" src/finetune.py --grad_ckpt --epochs 4 --hard_negs 1 --cands outputs/hybrid_full_cands.npz --pseudo outputs/pseudo2.json --out outputs/bert_ft_st3_full
  "$PYTHON" src/hybrid.py --model outputs/bert_ft_st3_full --name hybrid_st3_full --alpha 0.2
fi

"$PYTHON" src/rerank.py --model microsoft/deberta-v3-large --cands "$CANDS" --neg_depth 50 --pseudo outputs/pseudo2.json \
  --max_len 512 --lr 1e-5 --out outputs/reranker_st3_debL_full --name rerank_st3_debL_full --grad_ckpt --infer_bs 32 --beta 0.9
echo "Test predictions: outputs/rerank_st3_debL_full.csv (validation score above is not held out)"
# 6-run weighted RRF: both DeBERTa-large rerankers 0.25 each, the four base rerankers 0.125 each
# (Kaggle 0.78124, against 0.77258 for ensemble5_L05). run_prop.sh then adds the propagated list.
"$PYTHON" src/ensemble.py --runs rerank_st3_debL rerank_st3_debL_full rerank_st3_deb_full rerank_st3_l512_full rerank_st3_deb rerank_st3_l512 \
  --weights 0.25 0.25 0.125 0.125 0.125 0.125 --name ensemble6
echo "Ensemble: outputs/ensemble6.csv (validation score above is not held out)"
