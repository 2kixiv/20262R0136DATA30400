"""Weighted reciprocal rank fusion, and the final submission rebuilt from the saved rankings.

Run as a script (run_fuse.sh), this repeats the last two fusions of the pipeline on the files in rankings/:
    ensemble6 = the six cross-encoder rankings (scripts/run_large_full.sh)
    final     = ensemble6 (weight 1) + the feature propagation ranking (weight 0.5) (scripts/run_prop.sh)
It uses only the Python standard library and no randomness, so every machine writes the same file. The
SHA-256 of the result is compared with that of the file submitted to Kaggle.
"""
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RANKINGS = ROOT / "rankings"
OUTPUT = ROOT / "2021270653_final.csv"
SUBMITTED_SHA256 = "7a38524f1ecf6cad5ae015ebe8d3c8d927328d83ec730ceed4bc6d0a395b703b"  # Kaggle 0.79363

CROSS_ENCODERS = [  # (saved ranking, weight)
    ("rerank_st3_debL", 0.25),
    ("rerank_st3_debL_full", 0.25),
    ("rerank_st3_deb_full", 0.125),
    ("rerank_st3_l512_full", 0.125),
    ("rerank_st3_deb", 0.125),
    ("rerank_st3_l512", 0.125),
]
PROPAGATION = ("prop_lam2", 0.5)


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


def read_ranking(name):
    with open(RANKINGS / f"{name}.csv", newline="", encoding="utf-8") as f:
        header, *rows = csv.reader(f)
    return header, [r[0] for r in rows], [r[1:] for r in rows]


def main():
    names = [n for n, _ in CROSS_ENCODERS] + [PROPAGATION[0]]
    header, query_ids, _ = read_ranking(names[0])
    runs = []
    for name in names:
        _, ids, ranking = read_ranking(name)
        assert ids == query_ids, f"{name}: query order differs"
        runs.append(ranking)

    ensemble = fuse(runs[:-1], [w for _, w in CROSS_ENCODERS])
    final = fuse([ensemble, runs[-1]], [1.0, PROPAGATION[1]])
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([q] + items for q, items in zip(query_ids, final))

    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    print(f"Saved {len(final):,} predictions to {OUTPUT.name} (SHA-256 {digest})")
    if digest != SUBMITTED_SHA256:
        sys.exit("ERROR: this file differs from the Kaggle submission")
    print("OK: identical to the file submitted to Kaggle (0.79363)")


if __name__ == "__main__":
    main()
