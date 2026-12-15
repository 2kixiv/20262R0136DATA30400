#!/usr/bin/env bash
# Reproduce every result: BM25 -> zero-shot BERT -> fine-tuned BERT (LTR) -> hybrid -> cross-encoder rerank,
# then the stronger stage 1 (4 epochs + hard negatives from the first hybrid) and a cross-encoder retrained on its candidates,
# then self-training: confident test predictions become weighted pseudo labels and both stages are retrained with them (two rounds),
# then the cross-encoder backbone is swapped from BERT to DeBERTa-v3-base, and finally the DeBERTa and BERT rankings are fused.
# Usage: bash scripts/run.sh            (PYTHON=/path/to/python bash scripts/run.sh to pick an interpreter)
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-$(command -v python || command -v python3)}
FINAL=${FINAL:-ensemble_deb_l512}     # which outputs/<name>.csv becomes the Kaggle file
export TOKENIZERS_PARALLELISM=false
# On SageMaker only /home/ec2-user/SageMaker survives a stop, so keep the HF cache there.
if [ -d /home/ec2-user/SageMaker ]; then export HF_HOME=/home/ec2-user/SageMaker/hf; fi

"$PYTHON" -m pip install -q -r requirements.txt

"$PYTHON" src/bm25.py
"$PYTHON" src/dense.py --model google-bert/bert-base-uncased --name dense_zeroshot
"$PYTHON" src/finetune.py --out outputs/bert_ft
"$PYTHON" src/dense.py --model outputs/bert_ft --name dense_ft
"$PYTHON" src/hybrid.py --model outputs/bert_ft --name hybrid
"$PYTHON" src/rerank.py --cands outputs/hybrid_cands.npz --name rerank          # trains outputs/reranker
# Stage-1 strengthening: 4 epochs + 1 hard negative per query sampled from the first hybrid's train candidates.
"$PYTHON" src/finetune.py --epochs 4 --hard_negs 1 --cands outputs/hybrid_cands.npz --out outputs/bert_ft_e4hn
"$PYTHON" src/dense.py --model outputs/bert_ft_e4hn --name dense_ft_e4hn
"$PYTHON" src/hybrid.py --model outputs/bert_ft_e4hn --name hybrid_e4hn
"$PYTHON" src/rerank.py --skip_train --model outputs/reranker --cands outputs/hybrid_e4hn_cands.npz --name rerank_e4hn --skip_test
# Retrain the cross-encoder on the new candidates (negatives from the top 50, the same depth it reranks).
"$PYTHON" src/rerank.py --cands outputs/hybrid_e4hn_cands.npz --neg_depth 50 --out outputs/reranker_e4hn_nd50 --name rerank2_nd50
# Self-training: pseudo-label test queries where rerank2_nd50 and hybrid_e4hn agree on top-1 (weight = that rule's val precision),
# then retrain the bi-encoder (same recipe as e4hn) and the cross-encoder with the pseudo-labelled queries added.
"$PYTHON" src/pseudo.py --out outputs/pseudo.json
"$PYTHON" src/finetune.py --epochs 4 --hard_negs 1 --cands outputs/hybrid_cands.npz --pseudo outputs/pseudo.json --out outputs/bert_ft_st
"$PYTHON" src/dense.py --model outputs/bert_ft_st --name dense_ft_st
"$PYTHON" src/hybrid.py --model outputs/bert_ft_st --name hybrid_st
"$PYTHON" src/rerank.py --cands outputs/hybrid_st_cands.npz --neg_depth 50 --pseudo outputs/pseudo.json --out outputs/reranker_st2 --name rerank_st2
# Self-training round 2: new pseudo labels from rerank_st2 and hybrid_st, then retrain both stages again from bert-base.
"$PYTHON" src/pseudo.py --final outputs/rerank_st2.csv --hybrid outputs/hybrid_st.csv --val outputs/rerank_st2_val.npz --out outputs/pseudo2.json
"$PYTHON" src/finetune.py --epochs 4 --hard_negs 1 --cands outputs/hybrid_cands.npz --pseudo outputs/pseudo2.json --out outputs/bert_ft_st3
"$PYTHON" src/dense.py --model outputs/bert_ft_st3 --name dense_ft_st3
"$PYTHON" src/hybrid.py --model outputs/bert_ft_st3 --name hybrid_st3
"$PYTHON" src/rerank.py --cands outputs/hybrid_st3_cands.npz --neg_depth 50 --pseudo outputs/pseudo2.json --out outputs/reranker_st3 --name rerank_st3
# Same cross-encoder with 512 input tokens instead of 384 (384 cut 87% of review/item pairs).
"$PYTHON" src/rerank.py --cands outputs/hybrid_st3_cands.npz --neg_depth 50 --pseudo outputs/pseudo2.json --max_len 512 --out outputs/reranker_st3_l512 --name rerank_st3_l512
# Same recipe with a DeBERTa-v3-base backbone (pretrained on Wikipedia/BookCorpus/web text, no Amazon fine-tuning).
# It needs more memory than BERT: gradient checkpointing for training and 64 pairs per inference batch fit a 24 GB GPU.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PYTHON" src/rerank.py --model microsoft/deberta-v3-base --cands outputs/hybrid_st3_cands.npz --neg_depth 50 --pseudo outputs/pseudo2.json \
  --max_len 512 --out outputs/reranker_st3_deb --name rerank_st3_deb --grad_ckpt --infer_bs 64
# Ensemble: weighted RRF of the DeBERTa and BERT-512 top-10 rankings (weight chosen on validation; no GPU needed).
"$PYTHON" src/ensemble.py --runs rerank_st3_deb rerank_st3_l512 --name ensemble_deb_l512
# Training gold items: every training query has a different gold item, so they are unlikely answers for other queries.
# The TA answered on the LMS Q&A board that lowering or removing them is up to us, but that they can still be test answers,
# so both removal (0) and demotion (x0.1) are produced. Six runs are fused so that removed items leave enough candidates.
for LAM in 0 0.1; do
  "$PYTHON" src/ensemble.py --runs rerank_st3_deb rerank_st3_l512 rerank_st3 rerank_st2 rerank2_nd50 hybrid_st3 \
    --weights 0.3 0.3 0.1 0.1 0.1 0.1 --demote $LAM --name ensemble6_demote$LAM
done

cp "outputs/${FINAL}.csv" 2021270653_final.csv
echo "Final submission: 2021270653_final.csv (from outputs/${FINAL}.csv)"
cat outputs/val_results.tsv
