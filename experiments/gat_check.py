"""Label-graph attention (GAT) vs label GCN vs no graph for category classification, and how accurate the
query category must be before it helps reranking.

Reuses category.py (P5b models, cached bi-encoder embeddings outputs/category_emb.pt). Adds a GAT version of
the label encoder: attention weights over the leaf graph neighbours (self included) instead of the fixed
normalized adjacency, so a label can learn how much to borrow from its siblings.
Reports validation accuracy overall and by training frequency of the label, then a simulation: a fraction f
of validation queries get their gold category (one-hot) and the rest the predicted distribution; the category
match rescales the 18k fused RRF scores (best gamma), as in category.py.
Usage: python experiments/gat_check.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import OUT_DIR, TOP_K, get_device, load_categories, load_data, recall_at_k, set_seed
from category import GCNEnhancedClassifier, InnerProductClassifier, build_leaf_adj, predict, train_classifier
from ensemble import read_val


class LabelGAT(nn.Module):
    """One graph-attention layer over the label graph (Velickovic et al.), `heads` heads averaged."""

    def __init__(self, emb_dim, mask, heads=4, dropout=0.5):
        super().__init__()
        self.W = nn.Parameter(torch.empty(heads, emb_dim, emb_dim))
        self.a_src = nn.Parameter(torch.empty(heads, emb_dim))
        self.a_dst = nn.Parameter(torch.empty(heads, emb_dim))
        for p in (self.W, self.a_src, self.a_dst):
            nn.init.xavier_uniform_(p)
        self.register_buffer("mask", mask)
        self.dropout = nn.Dropout(dropout)

    def forward(self, H):
        Wh = torch.einsum("nd,hde->hne", H, self.W)                       # (heads, n, d)
        e = (Wh * self.a_src[:, None]).sum(-1)[:, :, None] + (Wh * self.a_dst[:, None]).sum(-1)[:, None, :]
        e = F.leaky_relu(e, 0.2).masked_fill(~self.mask, float("-inf"))
        att = self.dropout(torch.softmax(e, dim=-1))                       # (heads, n, n)
        return (att @ Wh).mean(0)


class GATEnhancedClassifier(nn.Module):
    def __init__(self, input_dim, label_emb, mask, dropout=0.5):
        super().__init__()
        self.proj = nn.Linear(input_dim, label_emb.size(1))
        self.gat = LabelGAT(label_emb.size(1), mask, dropout=dropout)
        self.label_emb = nn.Parameter(label_emb.clone())
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.proj(x)) @ self.gat(self.label_emb).T


def main():
    set_seed()
    device = get_device()
    catalog, trn, val, _ = load_data()
    ids = np.array([c["item_id"] for c in catalog])
    id2idx = {x: i for i, x in enumerate(ids)}
    labels = load_categories()
    lab2id = {p: i for i, p in enumerate(labels)}
    E = torch.load(OUT_DIR / "category_emb.pt")
    A_hat = build_leaf_adj(labels)
    mask = A_hat > 0
    print(f"label graph: {int(mask.sum()) - len(labels)} directed edges, mean degree {(mask.sum(1).float().mean() - 1):.1f}")
    y_trn = torch.tensor([lab2id[x["category_path"]] for x in trn])
    y_val = torch.tensor([lab2id[x["category_path"]] for x in val])
    trn_items = torch.tensor([id2idx[x["item_id"]] for x in trn])
    val_items = torch.tensor([id2idx[x["item_id"]] for x in val])
    freq = Counter(y_trn.tolist())
    fv = np.array([freq.get(int(c), 0) for c in y_val])
    print(f"label train frequency: min {min(freq.values())}, median {int(np.median(list(freq.values())))}, max {max(freq.values())}")
    buckets = [("<=20", fv <= 20), ("21-40", (fv > 20) & (fv <= 40)), (">40", fv > 40)]
    print("val share by label train frequency: " + ", ".join(f"{n} {m.mean():.3f}" for n, m in buckets))
    d = E["item"].shape[1]

    P = {}
    for target, X_tr, X_val in [("query", E["trn"], E["val"]), ("item", E["item"][trn_items], E["item"][val_items])]:
        for kind in ("inner", "gcn", "gat"):
            set_seed()
            m = {"inner": lambda: InnerProductClassifier(d, E["label"]),
                 "gcn": lambda: GCNEnhancedClassifier(d, E["label"], A_hat),
                 "gat": lambda: GATEnhancedClassifier(d, E["label"], mask)}[kind]()
            m = train_classifier(m, X_tr, y_trn, device)
            pv = predict(m, X_val, device)
            ok = (pv.argmax(1) == y_val).numpy()
            print(f"{target:5s}/{kind:5s} acc {ok.mean():.4f} | by freq " + " ".join(f"{n}:{ok[mk].mean():.3f}" for n, mk in buckets))
            P[(target, kind)] = (m, pv)

    # how accurate must the query category be? (inner-product classifiers, as chosen in category.py)
    Pq = P[("query", "inner")][1]
    Pd = predict(P[("item", "inner")][0], E["item"], device)
    Pd[trn_items] = F.one_hot(y_trn, len(labels)).float()
    onehot = F.one_hot(y_val, len(labels)).float()
    base = [read_val(n) for n in ["rerank_st3_debL", "rerank_st3_deb", "rerank_st3_l512"]]
    w = [0.8, 0.1, 0.1]
    gold = [x["item_id"] for x in val]
    rng = np.random.RandomState(0)
    order = rng.permutation(len(val))
    for f in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        use = np.zeros(len(val), bool)
        use[order[:int(f * len(val))]] = True
        Pv = torch.where(torch.from_numpy(use)[:, None], onehot, Pq)
        acc = (Pv.argmax(1) == y_val).float().mean().item()
        best = None
        for gamma in (0.0, 0.1, 0.25, 0.5, 1.0):
            fused = []
            for qi, lists in enumerate(zip(*base)):
                sc = defaultdict(float)
                for wt, ranking in zip(w, lists):
                    for r, dd in enumerate(ranking, start=1):
                        sc[dd] += wt / r
                keys = list(sc)
                s = (Pv[qi][None, :] * Pd[torch.tensor(keys)]).sum(-1).numpy()
                fs = {k: sc[k] * (s[j] + 1e-6) ** gamma for j, k in enumerate(keys)}
                fused.append(sorted(keys, key=lambda k: -fs[k])[:TOP_K])
            r10 = recall_at_k(ids[np.array(fused)].tolist(), gold)
            if best is None or r10 > best[1]:
                best = (gamma, r10)
        print(f"gold category for {f:.0%} of queries: query acc {acc:.3f} -> best gamma {best[0]} val R@10 {best[1]:.4f}")


if __name__ == "__main__":
    main()
