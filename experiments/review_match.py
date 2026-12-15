"""Review-to-review BM25: match a query's reviews to the reviews of each training item (lecture 9).

Documents are the 20,000 training instances (five reviews each, labelled with their gold item);
the query is the five test reviews. A test query whose product also appears in train_gold.json
should share wording with that product's training reviews (product names, parts, typical
complaints), which the catalog metadata may not contain. The output ranks training gold items only,
so it is meant to be fused with a catalog ranking (ensemble.py).

The provided data allows training on all of it (final_project.pdf, Provided Data). Kaggle showed that
many test answers are training gold items: removing them dropped Recall@10 from 0.7356 to 0.4572.

Validation: held-out validation golds are never training golds, so the real validation split
cannot measure this. As a proxy, each validation instance is split into a 2-review document that
joins the index and a 3-review query (proxy Recall@k below; fewer reviews than test, so pessimistic).
The ranking for the real validation queries is still saved for ensemble.py (it cannot contain the
answer, so fusing it can only lower the validation score).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bm25 import BM25
from common import OUT_DIR, load_data, log_result, recall_at_k, review_texts, set_seed, write_submission

DEPTH = 10


def top_scores(bm25, queries, k=DEPTH, batch=500):
    """Like BM25.search, but also returns the scores (for confidence analysis)."""
    idx, val = [], []
    for i in range(0, len(queries), batch):
        q = bm25.vec.transform(queries[i:i + batch])
        q.data[:] = 1.0
        s = np.round((q @ bm25.weights).toarray(), 4)
        top = np.argsort(-s, axis=1, kind="stable")[:, :k]
        idx.append(top)
        val.append(np.take_along_axis(s, top, axis=1))
    return np.vstack(idx), np.vstack(val)


def main():
    set_seed()
    catalog, trn, val, test = load_data()
    ids = np.array([c["item_id"] for c in catalog])
    id2idx = {x: i for i, x in enumerate(ids)}
    text = lambda inst, sl=slice(None): " ".join(review_texts(inst)[sl])

    # Proxy: training docs + 2-review halves of validation instances; queries = other 3 reviews.
    docs = [text(x) for x in trn] + [text(x, slice(3, 5)) for x in val]
    doc_item = np.array([id2idx[x["item_id"]] for x in trn + val])
    top, _ = top_scores(BM25(docs), [text(x, slice(0, 3)) for x in val])
    gold = [x["item_id"] for x in val]
    for k in (1, 5, 10):
        print(f"proxy (3 reviews vs 2, item in index) Recall@{k} = {recall_at_k(ids[doc_item[top]].tolist(), gold, k):.4f}")

    # Real validation queries against the training split (for ensemble.py; never contains the answer).
    bm25 = BM25([text(x) for x in trn])
    trn_item = np.array([id2idx[x["item_id"]] for x in trn])
    val_top, _ = top_scores(bm25, [text(x) for x in val])
    np.savez(OUT_DIR / "review_bm25_val.npz", final=trn_item[val_top])
    log_result("review_bm25", recall_at_k(ids[trn_item[val_top]].tolist(), gold))

    # Test queries against all 20,000 training instances.
    train = trn + val
    bm25 = BM25([text(x) for x in train])
    train_item = np.array([id2idx[x["item_id"]] for x in train])
    test_top, test_s = top_scores(bm25, [text(x) for x in test])
    np.savez(OUT_DIR / "review_bm25_test_scores.npz", items=train_item[test_top], scores=test_s)
    write_submission(OUT_DIR / "review_bm25.csv", test, ids[train_item[test_top]].tolist(), set(ids.tolist()))


if __name__ == "__main__":
    main()
