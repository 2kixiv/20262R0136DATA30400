#!/usr/bin/env bash
# Retrain the final pipeline on all 20,000 training instances (FULL_TRAIN=1: the 2,000 validation
# instances join the training split). About 39% of test answers are training gold items (README),
# so a model that has also seen the 2,000 validation products should find more of them.
# Run after run.sh (needs outputs/pseudo2.json). Hyperparameters are fixed to the values chosen on
# validation in run.sh (alpha, beta, ensemble weights), because validation is no longer held out.
# Gradient checkpointing (same gradients) lets the bi-encoder fit longer inputs, e.g. DOC_LEN=512 REV_LEN=256 (run_len.sh).
# Usage: bash run_full.sh            (PYTHON=/path/to/python, DOC_LEN=..., REV_LEN=...)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
export TOKENIZERS_PARALLELISM=false FULL_TRAIN=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -d /home/ec2-user/SageMaker ]; then export HF_HOME=/home/ec2-user/SageMaker/hf; fi
test -f outputs/pseudo2.json || { echo "run run.sh first (outputs/pseudo2.json)"; exit 1; }

"$PYTHON" finetune.py --grad_ckpt --out outputs/bert_ft_full
"$PYTHON" hybrid.py --model outputs/bert_ft_full --name hybrid_full --alpha 0.3
"$PYTHON" finetune.py --grad_ckpt --epochs 4 --hard_negs 1 --cands outputs/hybrid_full_cands.npz --pseudo outputs/pseudo2.json --out outputs/bert_ft_st3_full
"$PYTHON" hybrid.py --model outputs/bert_ft_st3_full --name hybrid_st3_full --alpha 0.2
"$PYTHON" rerank.py --model microsoft/deberta-v3-base --cands outputs/hybrid_st3_full_cands.npz --neg_depth 50 --pseudo outputs/pseudo2.json \
  --max_len 512 --out outputs/reranker_st3_deb_full --name rerank_st3_deb_full --grad_ckpt --infer_bs 64 --beta 0.9
"$PYTHON" rerank.py --cands outputs/hybrid_st3_full_cands.npz --neg_depth 50 --pseudo outputs/pseudo2.json \
  --max_len 512 --out outputs/reranker_st3_l512_full --name rerank_st3_l512_full --beta 0.6
"$PYTHON" ensemble.py --runs rerank_st3_deb_full rerank_st3_l512_full --weights 0.5 0.5 --name ensemble_deb_l512_full

echo "Full-data predictions: outputs/ensemble_deb_l512_full.csv (validation scores above are not held out)"
