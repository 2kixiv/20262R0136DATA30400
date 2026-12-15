#!/usr/bin/env bash
# Retrain the final pipeline on all 20,000 training instances (FULL_TRAIN=1: the 2,000 validation
# instances join the training split). Many test answers are training gold items (docs/experiments.md),
# so a model that has also seen the 2,000 validation products should find more of them.
# Run after run.sh (needs outputs/pseudo2.json). Hyperparameters are fixed to the values chosen on
# validation in run.sh (alpha, beta, ensemble weights), because validation is no longer held out.
# The bi-encoder reads 512 tokens per item and 256 per review (run_len.sh: candidate Recall@50 0.8080 -> 0.8160);
# gradient checkpointing (same gradients) keeps these longer batches in GPU memory.
# Submission before run_large.sh: weighted RRF of these two full-data rerankers and the two 18k rerankers from run.sh
# (Kaggle: 18k pair 0.73562, full pair 0.74075, all four 0.74911).
# Usage: bash scripts/run_full.sh            (PYTHON=/path/to/python; DOC_LEN/REV_LEN override the lengths)
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-$(command -v python || command -v python3)}
export DOC_LEN=${DOC_LEN:-512} REV_LEN=${REV_LEN:-256}
export TOKENIZERS_PARALLELISM=false FULL_TRAIN=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -d /home/ec2-user/SageMaker ]; then export HF_HOME=/home/ec2-user/SageMaker/hf; fi
test -f outputs/pseudo2.json || { echo "run run.sh first (outputs/pseudo2.json)"; exit 1; }

"$PYTHON" src/finetune.py --grad_ckpt --out outputs/bert_ft_full
"$PYTHON" src/hybrid.py --model outputs/bert_ft_full --name hybrid_full --alpha 0.3
"$PYTHON" src/finetune.py --grad_ckpt --epochs 4 --hard_negs 1 --cands outputs/hybrid_full_cands.npz --pseudo outputs/pseudo2.json --out outputs/bert_ft_st3_full
"$PYTHON" src/hybrid.py --model outputs/bert_ft_st3_full --name hybrid_st3_full --alpha 0.2
"$PYTHON" src/rerank.py --model microsoft/deberta-v3-base --cands outputs/hybrid_st3_full_cands.npz --neg_depth 50 --pseudo outputs/pseudo2.json \
  --max_len 512 --out outputs/reranker_st3_deb_full --name rerank_st3_deb_full --grad_ckpt --infer_bs 64 --beta 0.9
"$PYTHON" src/rerank.py --cands outputs/hybrid_st3_full_cands.npz --neg_depth 50 --pseudo outputs/pseudo2.json \
  --max_len 512 --out outputs/reranker_st3_l512_full --name rerank_st3_l512_full --beta 0.6
"$PYTHON" src/ensemble.py --runs rerank_st3_deb_full rerank_st3_l512_full --weights 0.5 0.5 --name ensemble_deb_l512_full
# Four-way fusion with the 18k rerankers (equal weights; validation cannot choose them, since it is now trained on).
"$PYTHON" src/ensemble.py --runs rerank_st3_deb_full rerank_st3_l512_full rerank_st3_deb rerank_st3_l512 \
  --weights 0.25 0.25 0.25 0.25 --name ensemble4_full_18k

cp outputs/ensemble4_full_18k.csv 2021270653_final.csv
echo "Submission: 2021270653_final.csv (from outputs/ensemble4_full_18k.csv; validation scores above are not held out)"
echo "run_large.sh then adds DeBERTa-v3-large and writes the final submission"
