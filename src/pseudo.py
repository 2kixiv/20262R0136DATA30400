"""Pseudo labels for self-training (lecture 6 / assignment P2c; soft labels, lecture 15).

A test query is pseudo-labelled with its final top-1 item only when the first stage agrees
(final top-1 == hybrid top-1). The same rule applied to the validation run gives its precision,
which becomes the weight of every pseudo label: a wrong label then costs less than a real one.
Output: {query_id: [item_id, weight]} for finetune.py / rerank.py --pseudo.
"""
import argparse
import csv
import json

import numpy as np

from common import OUT_DIR, load_data


def read_top(path):
    with open(path, encoding="utf-8") as f:
        return {row[0]: row[1:] for row in list(csv.reader(f))[1:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", default=str(OUT_DIR / "rerank2_nd50.csv"), help="final test submission")
    parser.add_argument("--hybrid", default=str(OUT_DIR / "hybrid_e4hn.csv"), help="first-stage test submission")
    parser.add_argument("--val", default=str(OUT_DIR / "rerank2_nd50_val.npz"), help="saved by rerank.py")
    parser.add_argument("--out", default=str(OUT_DIR / "pseudo.json"))
    args = parser.parse_args()

    catalog, _, val, _ = load_data()
    idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    run = np.load(args.val)
    gold = np.array([idx[x["item_id"]] for x in val])
    agree = run["final"][:, 0] == run["hybrid"][:, 0]
    weight = float(np.mean(run["final"][agree, 0] == gold[agree]))
    print(f"validation: rule keeps {agree.mean():.3f} of queries, top-1 precision {weight:.3f} "
          f"(all queries {np.mean(run['final'][:, 0] == gold):.3f})")

    final, hybrid = read_top(args.final), read_top(args.hybrid)
    labels = {q: [top[0], round(weight, 4)] for q, top in final.items() if top[0] == hybrid[q][0]}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(labels, f)
    print(f"test: {len(labels)} of {len(final)} queries pseudo-labelled (weight {weight:.3f}) -> {args.out}")


if __name__ == "__main__":
    main()
