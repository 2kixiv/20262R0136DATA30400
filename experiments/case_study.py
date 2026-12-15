"""Error analysis on the validation split for the report's case study.

Reads the validation rankings saved by rerank.py (hybrid top-k, cross-encoder top-k, final top-10),
adds BM25 alone, and writes outputs/case_study.md: outcome counts per stage, Recall@10 by group,
and example queries (reranker fixes, reranker breaks, first-stage misses). Runs locally on CPU.
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bm25 import BM25
from common import OUT_DIR, TOP_K, item_text, load_data, review_texts

TOKEN = re.compile(r"[a-z0-9]+")


def rank_of(run, gold):
    """1-based rank of the gold index in each row, 0 if absent."""
    hit = run == gold[:, None]
    return np.where(hit.any(1), hit.argmax(1) + 1, 0)


def jaccard(a, b):
    a, b = set(TOKEN.findall(a.lower())), set(TOKEN.findall(b.lower()))
    return len(a & b) / max(1, len(a | b))


def show(f, title, inst, catalog, gold, runs, n_chars=300):
    f.write(f"\n#### {title} — {inst['query_id']}\n\n")
    f.write(f"- Category: {inst['category_path']}\n")
    f.write(f"- Gold: {catalog[gold]['title']} (store: {catalog[gold]['store']})\n")
    for name, run in runs.items():
        r = list(run).index(gold) + 1 if gold in run else "–"
        f.write(f"- {name}: gold rank {r}; top-3 = " +
                " | ".join(catalog[d]["title"][:80] for d in run[:3]) + "\n")
    f.write("- Reviews:\n")
    for t in review_texts(inst):
        f.write(f"  - {t[:n_chars]}{'…' if len(t) > n_chars else ''}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val", default=str(OUT_DIR / "rerank_val.npz"), help="saved by rerank.py")
    parser.add_argument("--out", default=str(OUT_DIR / "case_study.md"))
    parser.add_argument("--examples", type=int, default=3, help="examples per group")
    args = parser.parse_args()

    catalog, _, val, _ = load_data()
    id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    gold = np.array([id2idx[x["item_id"]] for x in val])
    saved = np.load(args.val)
    hybrid, ce, final = saved["hybrid"], saved["ce"], saved["final"]
    depth = hybrid.shape[1]
    bm25 = BM25([item_text(c) for c in catalog]).search([" ".join(review_texts(x)) for x in val], k=depth)

    r_bm25, r_hyb, r_fin = rank_of(bm25, gold), rank_of(hybrid, gold), rank_of(final, gold)
    hit = lambda r: (r > 0) & (r <= TOP_K)
    h_bm25, h_hyb, h_fin = hit(r_bm25), hit(r_hyb), hit(r_fin)

    groups = {
        "reranker fixed (hybrid miss@10 -> final hit)": ~h_hyb & h_fin,
        "reranker broke (hybrid hit@10 -> final miss)": h_hyb & ~h_fin,
        f"in hybrid top-{depth} but final miss": (r_hyb > 0) & ~h_fin,
        f"first-stage miss (not in hybrid top-{depth})": r_hyb == 0,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(f"# Case study (validation, n={len(val)})\n\n## Recall@10 by stage\n\n")
        f.write(f"- BM25 {h_bm25.mean():.4f} | hybrid {h_hyb.mean():.4f} | final {h_fin.mean():.4f}\n")
        f.write(f"- hybrid Recall@{depth} (reranking ceiling) {(r_hyb > 0).mean():.4f}\n")
        f.write(f"- final top-1 accuracy {(r_fin == 1).mean():.4f}\n\n## Outcome groups\n\n")
        for name, m in groups.items():
            f.write(f"- {name}: {m.sum()} ({m.mean():.1%})\n")

        f.write("\n## Recall@10 by top-level category (n >= 30)\n\n| Category | n | BM25 | Hybrid | Final |\n|---|---|---|---|---|\n")
        top = np.array([x["category_path"].split(" > ")[0] for x in val])
        for cat, n in Counter(top).most_common():
            if n >= 30:
                m = top == cat
                f.write(f"| {cat} | {n} | {h_bm25[m].mean():.3f} | {h_hyb[m].mean():.3f} | {h_fin[m].mean():.3f} |\n")

        f.write("\n## Recall@10 by input properties\n\n")
        words = np.array([sum(len(t.split()) for t in review_texts(x)) for x in val])
        for lo, hi in [(0, 150), (150, 300), (300, 600), (600, 10 ** 9)]:
            m = (words >= lo) & (words < hi)
            f.write(f"- review words {lo}–{hi if hi < 10 ** 9 else '∞'} (n={m.sum()}): "
                    f"BM25 {h_bm25[m].mean():.3f}, final {h_fin[m].mean():.3f}\n")
        nodesc = np.array([not catalog[g]["description"].strip() for g in gold])
        for name, m in [("gold has no description", nodesc), ("gold has description", ~nodesc)]:
            f.write(f"- {name} (n={m.sum()}): BM25 {h_bm25[m].mean():.3f}, final {h_fin[m].mean():.3f}\n")

        miss = ~h_fin
        sim = np.array([jaccard(catalog[final[i, 0]]["title"], catalog[gold[i]]["title"]) for i in range(len(val))])
        same_store = np.array([catalog[final[i, 0]]["store"] == catalog[gold[i]]["store"] for i in range(len(val))])
        f.write(f"\n## Final misses (n={miss.sum()}): what the top-1 prediction looks like\n\n")
        f.write(f"- same store as gold: {same_store[miss].mean():.1%}\n")
        f.write(f"- title token Jaccard with gold: mean {sim[miss].mean():.3f}; >= 0.5 for {(sim[miss] >= 0.5).mean():.1%}\n")
        # Sibling variant: same store and a similar title (e.g. the same product in another colour or size).
        sibling = np.array([any(d != gold[i] and catalog[d]["store"] == catalog[gold[i]]["store"] and
                                jaccard(catalog[d]["title"], catalog[gold[i]]["title"]) >= 0.4 for d in final[i])
                            for i in range(len(val))])
        f.write(f"- top-10 contains a sibling variant of the gold (same store, title Jaccard >= 0.4): "
                f"{sibling[miss].mean():.1%} of misses, {sibling[~miss].mean():.1%} of hits\n")

        rng = np.random.RandomState(0)
        runs_of = lambda i: {"BM25": bm25[i], "Hybrid": hybrid[i], "Cross-encoder": ce[i], "Final": final[i]}
        f.write("\n## Examples\n")
        for name, m in groups.items():
            f.write(f"\n### {name}\n")
            for i in rng.permutation(np.flatnonzero(m))[:args.examples]:
                show(f, name.split(" (")[0], val[i], catalog, gold[i], runs_of(i))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
