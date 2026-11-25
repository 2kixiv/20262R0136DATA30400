"""BM25 baseline: catalog metadata as documents, the five concatenated reviews as one query.

BM25 is implemented with sparse matrices (rank_bm25 is too slow for 50k docs x 20k long queries).
"""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from common import (OUT_DIR, TOP_K, item_text, load_data, log_result, recall_at_k,
                    review_texts, set_seed, write_submission)

K1, B = 1.5, 0.75


class BM25:
    def __init__(self, docs, k1=K1, b=B):
        self.vec = CountVectorizer(stop_words="english", dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsr()
        n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        norm = k1 * (1 - b + b * dl / dl.mean())
        tf.data = tf.data * (k1 + 1) / (tf.data + np.repeat(norm, np.diff(tf.indptr)))
        self.weights = (tf @ sp.diags(idf)).T.tocsr()  # vocab x docs

    def search(self, queries, k=TOP_K, batch=500):
        out = []
        for i in range(0, len(queries), batch):
            q = self.vec.transform(queries[i:i + batch])
            q.data[:] = 1.0  # each distinct query term counts once
            # Round away float-summation noise across library versions, then a stable sort
            # breaks ties by catalog index so the ranking is identical on every machine.
            scores = np.round((q @ self.weights).toarray(), 4)
            out.append(np.argsort(-scores, axis=1, kind="stable")[:, :k])
        return np.vstack(out)


def main():
    set_seed()
    catalog, _, val, test = load_data()
    ids = np.array([c["item_id"] for c in catalog])
    bm25 = BM25([item_text(c) for c in catalog])

    def query(inst):
        return " ".join(review_texts(inst))

    val_top = bm25.search([query(x) for x in val])
    log_result("bm25", recall_at_k(ids[val_top].tolist(), [x["item_id"] for x in val]))

    test_top = bm25.search([query(x) for x in test])
    write_submission(OUT_DIR / "bm25.csv", test, ids[test_top].tolist(), set(ids))


if __name__ == "__main__":
    main()
