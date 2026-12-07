"""Ensemble of two finished runs by weighted reciprocal rank fusion (assignment P4b).

score(d) = w / rank_A(d) + (1 - w) / rank_B(d) over each run's top 10, the same fusion as hybrid.py.
w is chosen on validation (from the runs' `outputs/<name>_val.npz`, written by rerank.py) and then
applied to their test predictions (`outputs/<name>.csv`). No model is run, so this needs no GPU.
"""
import argparse
import csv

import numpy as np

from common import OUT_DIR, load_data, log_result, recall_at_k, write_submission
from hybrid import ALPHAS, rrf


def read_submission(path, test):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    assert [r[0] for r in rows] == [x["query_id"] for x in test], f"{path}: not in test order"
    return [r[1:] for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs=2, default=["rerank_st3_deb", "rerank_st3_l512"], help="run A, run B")
    parser.add_argument("--name", default="ensemble_deb_l512")
    args = parser.parse_args()

    catalog, _, val, test = load_data()
    ids = np.array([c["item_id"] for c in catalog])
    gold = [x["item_id"] for x in val]
    val_a, val_b = (np.load(OUT_DIR / f"{n}_val.npz")["final"] for n in args.runs)
    scores = {w: recall_at_k(ids[rrf(val_a, val_b, w)].tolist(), gold) for w in ALPHAS}
    for w, r in scores.items():
        print(f"w={w:.1f}  val Recall@10={r:.4f}")
    best = max(ALPHAS, key=scores.get)
    log_result(f"{args.name}(w={best})", scores[best])

    test_a, test_b = (read_submission(OUT_DIR / f"{n}.csv", test) for n in args.runs)
    fused = rrf(test_a, test_b, best)
    write_submission(OUT_DIR / f"{args.name}.csv", test, fused.tolist(), set(ids.tolist()))


if __name__ == "__main__":
    main()
