#!/usr/bin/env bash
# Stage-1 input length experiment (assignment P4c truncates at 512 tokens). Our bi-encoder reads 256 tokens per
# item and 128 per review, which cuts 52% of item texts and 22% of reviews (bert-base tokenizer, 3,000-sample check).
# Lengthening the cross-encoder input (384 -> 512) gave +2.15%p, and stage-1 misses are the largest error source,
# so this reruns stage 1 of run.sh (bert_ft -> hybrid -> bert_ft_st3 -> hybrid_st3) with DOC_LEN/REV_LEN raised and
# nothing else changed. Compare with hybrid_st3: validation Recall@10 0.5560, candidate Recall@50 0.8090 (RTX 4090 run).
# Gradient checkpointing keeps the longer batches in memory (same gradients).
# Usage: bash scripts/run_len.sh      (DOC_LEN=512 REV_LEN=256 by default; PYTHON=/path/to/python)
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-$(command -v python || command -v python3)}
export DOC_LEN=${DOC_LEN:-512} REV_LEN=${REV_LEN:-256}
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
test -f outputs/pseudo2.json || { echo "run run.sh first (outputs/pseudo2.json)"; exit 1; }
S=len${DOC_LEN}_${REV_LEN}

"$PYTHON" src/finetune.py --grad_ckpt --out outputs/bert_ft_$S
"$PYTHON" src/hybrid.py --model outputs/bert_ft_$S --name hybrid_$S
"$PYTHON" src/finetune.py --grad_ckpt --epochs 4 --hard_negs 1 --cands outputs/hybrid_${S}_cands.npz --pseudo outputs/pseudo2.json \
  --out outputs/bert_ft_st3_$S
"$PYTHON" src/hybrid.py --model outputs/bert_ft_st3_$S --name hybrid_st3_$S

# Candidate recall on validation: how often the gold item reaches the reranker (top 50) and the final list (top 10).
for N in hybrid_$S hybrid_st3_$S; do
  "$PYTHON" -c "
import numpy as np
from common import load_data
catalog, _, val, _ = load_data()
ids = np.array([c['item_id'] for c in catalog])
cands = ids[np.load('outputs/${N}_cands.npz')['val']]
gold = np.array([x['item_id'] for x in val])[:, None]
print('$N', ' '.join(f'R@{k}={(cands[:, :k] == gold).any(1).mean():.4f}' for k in (10, 20, 50)))"
done
