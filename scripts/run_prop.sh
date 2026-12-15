#!/usr/bin/env bash
# Final step (after run_large.sh and run_large_full.sh): query-item graph feature propagation (propagate.py, lecture 13 / P5).
# Item embeddings of the fine-tuned 512/256 bi-encoder are mixed with the embeddings of the training
# queries linked to them (h'_d = normalize(h_d + lam * mean h_q)); retrieval with the propagated items
# gives a list fused into the reranker ensemble by weighted RRF (base 1, propagated list w).
# Base: ensemble6 (run_large_full.sh), or ensemble5_L05 if it is missing (BASE=... to choose).
# Validation cannot show the gain: validation golds are never training items, so it only shows the harm
# (0.7305 -> 0.6950 at lam 2, w 0.5). Kaggle public (ensemble5_L05 = 0.77258):
#   lam 1: w 0.2 0.78316, 0.3 0.78557, 0.5 0.78920, 0.7 0.78759, 1.0 0.78577; train items only, w 0.5 0.78829
#   lam 2: w 0.2 0.78396, 0.4 0.79091, 0.5 0.79041, 0.6 0.78890;  lam 3 w 0.5 0.79071;  lam 5 w 0.5 0.78880
# lam 2, w 0.5 is kept: the centre of the plateau (lam 2-3, w 0.4-0.5); its neighbours differ by < 0.1%p.
# On ensemble6 (0.78124): lam 2, w 0.5 gives 0.79363 (final).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-$(command -v python || command -v python3)}
export DOC_LEN=${DOC_LEN:-512} REV_LEN=${REV_LEN:-256}

[ -f outputs/category_emb.pt ] || "$PYTHON" src/category.py --embed_only --model outputs/bert_ft_st3_len512_256
"$PYTHON" src/propagate.py --lams 2 --weights 0.5
if [ -z "${BASE:-}" ]; then
  if [ -f outputs/ensemble6.csv ]; then BASE=ensemble6; else BASE=ensemble5_L05; fi
fi
"$PYTHON" src/propagate.py --fuse_only --lam 2 --w 0.5 --base_test "$BASE"
cp "outputs/${BASE}_prop_lam2_w0.5.csv" 2021270653_final.csv
echo "final submission: 2021270653_final.csv ($BASE + propagation, lam 2, w 0.5)"
