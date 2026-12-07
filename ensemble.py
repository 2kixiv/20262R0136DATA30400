"""Ensemble of finished runs by weighted reciprocal rank fusion (assignment P4b).

score(d) = sum_k w_k / rank_k(d) over each run's top 10, the same fusion as hybrid.py.
Validation rankings come from `outputs/<name>_val.npz` ("final", written by rerank.py) or, for a
hybrid run, `outputs/<name>_cands.npz` ("val", written by hybrid.py); test rankings come from
`outputs/<name>.csv`. No model is run, so this needs no GPU.

--demote λ multiplies the fused score of every training gold item by λ (λ = 0 removes them).
Every training query has a different gold item, so a training gold item is unlikely (but, per the
TA on the LMS Q&A board, not impossible) to be the answer to another query. On validation only the
golds of the 18,000 training-split queries are demoted (never the held-out validation golds); on
test, the golds of all 20,000 training queries are.
With two runs and no --weights, the weight of the first run is chosen on validation.
"""
import argparse
import csv

import numpy as np

from common import OUT_DIR, load_data, load_json, log_result, recall_at_k, write_submission
from hybrid import ALPHAS


def read_submission(path, test):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    assert [r[0] for r in rows] == [x["query_id"] for x in test], f"{path}: not in test order"
    return [r[1:] for r in rows]


def read_val(name):
    path = OUT_DIR / f"{name}_val.npz"
    if path.exists():
        return np.load(path)["final"]
    return np.load(OUT_DIR / f"{name}_cands.npz")["val"][:, :10]


def fuse(runs, weights, demoted=frozenset(), lam=1.0, k=10):
    """Weighted RRF of several ranked lists per query; ties keep first-seen order (deterministic)."""
    fused = []
    for lists in zip(*runs):
        scores = {}
        for w, ranking in zip(weights, lists):
            for rank, d in enumerate(ranking, start=1):
                scores[d] = scores.get(d, 0.0) + w / rank
        for d in scores:
            if d in demoted:
                scores[d] *= lam
        fused.append(sorted(scores, key=lambda d: -scores[d])[:k])
    return fused


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["rerank_st3_deb", "rerank_st3_l512"])
    parser.add_argument("--weights", nargs="+", type=float, help="one per run (default: chosen on validation for two runs)")
    parser.add_argument("--demote", type=float, default=1.0, help="score multiplier for training gold items (0 removes them)")
    parser.add_argument("--name", default="ensemble_deb_l512")
    args = parser.parse_args()

    catalog, trn, val, test = load_data()
    ids = np.array([c["item_id"] for c in catalog])
    id2idx = {x: i for i, x in enumerate(ids)}
    gold = [x["item_id"] for x in val]
    val_runs = [read_val(n) for n in args.runs]
    trn_gold = {id2idx[x["item_id"]] for x in trn}

    def val_score(weights):
        return recall_at_k(ids[np.array(fuse(val_runs, weights, trn_gold, args.demote))].tolist(), gold)

    if args.weights:
        assert len(args.weights) == len(args.runs)
        weights = args.weights
    else:
        assert len(args.runs) == 2, "give --weights for more than two runs"
        scores = {w: val_score([w, 1 - w]) for w in ALPHAS}
        for w, r in scores.items():
            print(f"w={w:.1f}  val Recall@10={r:.4f}")
        best = max(ALPHAS, key=scores.get)
        weights = [best, 1 - best]
    label = ",".join(f"{w:g}" for w in weights) + (f"; demote={args.demote:g}" if args.demote != 1.0 else "")
    log_result(f"{args.name}({label})", val_score(weights))

    all_train_gold = {x["item_id"] for x in load_json("train_gold.json")}
    test_runs = [read_submission(OUT_DIR / f"{n}.csv", test) for n in args.runs]
    fused = fuse(test_runs, weights, all_train_gold, args.demote)
    write_submission(OUT_DIR / f"{args.name}.csv", test, fused, set(ids.tolist()))


if __name__ == "__main__":
    main()
