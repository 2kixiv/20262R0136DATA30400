"""Hybrid retriever: weighted reciprocal rank fusion (RRF) of BM25 and the dense bi-encoder.

score(d) = alpha / rank_BM25(d) + (1 - alpha) / rank_dense(d)   (assignment P4b)
Each retriever contributes its top-`depth` list. alpha is chosen on the validation split.
The fused top-`cand_k` lists for train / validation / test are saved for the reranker (rerank.py).
"""
import argparse
from collections import defaultdict

import numpy as np
from transformers import AutoModel, AutoTokenizer

from bm25 import BM25
from common import (OUT_DIR, TOP_K, get_device, item_text, load_data, log_result, recall_at_k,
                    review_texts, set_seed, write_submission)
from dense import DOC_LEN, encode, encode_queries, search

ALPHAS = [round(a, 1) for a in np.arange(0, 1.01, 0.1)]


def rrf(run_a, run_b, alpha, k=TOP_K):
    """Fuse two ranked index lists per query; ties keep first-seen order (deterministic)."""
    fused = []
    for a, b in zip(run_a, run_b):
        scores = defaultdict(float)
        for rank, d in enumerate(a, start=1):
            scores[d] += alpha / rank
        for rank, d in enumerate(b, start=1):
            scores[d] += (1 - alpha) / rank
        fused.append(sorted(scores, key=lambda d: -scores[d])[:k])
    return np.array(fused)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(OUT_DIR / "bert_ft"), help="fine-tuned bi-encoder")
    parser.add_argument("--depth", type=int, default=100, help="candidates taken from each retriever")
    parser.add_argument("--name", default="hybrid")
    parser.add_argument("--cand_k", type=int, default=50, help="fused candidates saved for reranking")
    parser.add_argument("--alpha", type=float, default=None, help="fixed BM25 weight (default: chosen on validation)")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    catalog, trn, val, test = load_data()
    ids = np.array([c["item_id"] for c in catalog])
    docs = [item_text(c) for c in catalog]
    gold = [x["item_id"] for x in val]

    splits = {"trn": trn, "val": val, "test": test}

    bm25 = BM25(docs)
    sparse = {s: bm25.search([" ".join(review_texts(x)) for x in xs], k=args.depth) for s, xs in splits.items()}

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)
    d_emb = encode(model, tok, docs, DOC_LEN, device)
    dense = {s: search(encode_queries(model, tok, xs, device), d_emb, k=args.depth) for s, xs in splits.items()}

    # alpha = 1 is BM25 alone, alpha = 0 is dense alone.
    scores = {a: recall_at_k(ids[rrf(sparse["val"], dense["val"], a)].tolist(), gold) for a in ALPHAS}
    for a, r in scores.items():
        print(f"alpha={a:.1f}  val Recall@{TOP_K}={r:.4f}")
    best = max(ALPHAS, key=scores.get) if args.alpha is None else args.alpha
    print(f"{'best' if args.alpha is None else 'fixed'} alpha = {best}")
    log_result(f"{args.name}(alpha={best})", scores.get(best, recall_at_k(ids[rrf(sparse["val"], dense["val"], best)].tolist(), gold)))

    cands = {s: rrf(sparse[s], dense[s], best, k=args.cand_k) for s in splits}
    for k in (10, 20, 30, 50):
        if k <= args.cand_k:
            print(f"hybrid val Recall@{k} = {recall_at_k(ids[cands['val']].tolist(), gold, k):.4f}")
    np.savez(OUT_DIR / f"{args.name}_cands.npz", alpha=best, **cands)
    write_submission(OUT_DIR / f"{args.name}.csv", test, ids[cands["test"][:, :TOP_K]].tolist(), set(ids))


if __name__ == "__main__":
    main()
