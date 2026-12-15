"""Category signal from the taxonomy: label-GCN category classification (assignment P5b) for reranking.

Every training instance has a leaf category (category_taxonomy.txt, 500 leaves); catalog items and test
queries do not. Two classifiers predict the leaf category from bi-encoder embeddings:
  * query classifier: mean review embedding of the query -> category (trained on the training split);
  * item classifier: item embedding -> category (trained on the training-split gold items, the only labelled
    items; P2c/P5b "limited labels"). Known labels of those items replace their predictions.
Both use the assignment P5b models: InnerProductClassifier (projected input . label embeddings) and
GCNEnhancedClassifier (label embeddings refined by a GCN over the leaf graph of build_leaf_adj).
Label embeddings start from the bi-encoder embedding of each category path.

The category match of query q and item d is s(q, d) = p_q . p_d (probability that both share a leaf).
It is used in two ways, both tuned on validation against the held-out 18k rerankers (--base):
  * list: the hybrid top-50 candidates re-sorted by s (ties keep hybrid order) -> a top-10 list fused by
    weighted RRF with the base runs (ensemble.py can fuse it: outputs/<name>_val.npz and <name>.csv);
  * scale: the fused RRF score of each base candidate multiplied by s^gamma.
An oracle with the gold query category bounds what a perfect query classifier could add.
Writes outputs/<name>_val.npz, outputs/<name>.csv and outputs/<name>_probs.npz (float16 p_q for test, p_d).
Usage: DOC_LEN=512 REV_LEN=256 python src/category.py --model outputs/bert_ft_st3_len512_256 \
         --cands outputs/hybrid_st3_len512_256_cands.npz
"""
import argparse
import copy
import itertools
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer

from common import OUT_DIR, TOP_K, get_device, item_text, load_categories, load_data, recall_at_k, set_seed, write_submission
from dense import DOC_LEN, encode, encode_queries
from ensemble import read_val
from fuse import fuse


def build_leaf_adj(labels, decay=0.01, max_edges=10):
    """Assignment P5b utils.build_leaf_adj: leaves linked through their deepest common ancestor."""
    anc = [{" > ".join(p.split(" > ")[:d]) for d in range(1, len(p.split(" > ")))} for p in labels]
    n = len(labels)
    A = np.eye(n, dtype=np.float32)
    edges = defaultdict(list)
    for u, v in itertools.combinations(range(n), 2):
        common = anc[u] & anc[v]
        if not common:
            continue
        w = decay ** (len(labels[u].split(" > ")) - max(len(c.split(" > ")) for c in common))
        edges[u].append((v, w))
        edges[v].append((u, w))
    for u, neigh in edges.items():
        for v, w in sorted(neigh, key=lambda x: -x[1])[:max_edges]:
            A[u, v] = A[v, u] = max(A[u, v], w)
    d = 1.0 / np.sqrt(A.sum(1) + 1e-8)
    return torch.from_numpy(d[:, None] * A * d[None, :]).float()


class InnerProductClassifier(nn.Module):
    def __init__(self, input_dim, label_emb):
        super().__init__()
        self.proj = nn.Linear(input_dim, label_emb.size(1))
        self.label_emb = nn.Parameter(label_emb.clone())

    def forward(self, x):
        return self.proj(x) @ self.label_emb.T


class LabelGCN(nn.Module):
    def __init__(self, emb_dim, num_layers=1, dropout=0.5):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.empty(emb_dim, emb_dim)) for _ in range(num_layers)])
        for W in self.weights:
            nn.init.xavier_uniform_(W)
        self.dropout = nn.Dropout(dropout)

    def forward(self, H, A_hat):
        for i, W in enumerate(self.weights):
            H = (A_hat @ H) @ W
            if i < len(self.weights) - 1:
                H = self.dropout(F.relu(H))
        return H


class GCNEnhancedClassifier(nn.Module):
    def __init__(self, input_dim, label_emb, A_hat, num_layers=1, dropout=0.5):
        super().__init__()
        self.proj = nn.Linear(input_dim, label_emb.size(1))
        self.gcn = LabelGCN(label_emb.size(1), num_layers, dropout)
        self.label_emb = nn.Parameter(label_emb.clone())
        self.register_buffer("A_hat", A_hat)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.proj(x)) @ self.gcn(self.label_emb, self.A_hat).T


def train_classifier(model, X, y, device, lr=2e-4, batch_size=64, patience=5, max_epochs=500):
    """P5b loop: AdamW, cross-entropy, early stopping on a 20% split of the labelled data."""
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(X), generator=g)
    n_dev = len(X) // 5
    dev, tr = perm[:n_dev], perm[n_dev:]
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    best, best_state, bad = -1.0, None, 0
    for _ in range(max_epochs):
        model.train()
        order = tr[torch.randperm(len(tr), generator=g)]
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            loss = F.cross_entropy(model(X[b].to(device)), y[b].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = (predict(model, X[dev], device).argmax(1) == y[dev]).float().mean().item()
        if acc > best:
            best, best_state, bad = acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, X, device, batch_size=4096):
    model.eval()
    return torch.cat([F.softmax(model(X[i:i + batch_size].to(device)), -1).cpu() for i in range(0, len(X), batch_size)])


def report(name, P, y):
    pred = P.argmax(1).numpy()
    print(f"  {name:28s} acc={np.mean(pred == y.numpy()):.4f}  F1-macro={f1_score(y.numpy(), pred, average='macro'):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(OUT_DIR / "bert_ft_st3_len512_256"))
    parser.add_argument("--cands", default=str(OUT_DIR / "hybrid_st3_len512_256_cands.npz"))
    parser.add_argument("--base", nargs="+", default=["rerank_st3_debL", "rerank_st3_deb", "rerank_st3_l512"])
    parser.add_argument("--base_weights", nargs="+", type=float, default=[0.8, 0.1, 0.1])
    parser.add_argument("--name", default="category")
    parser.add_argument("--embed_only", action="store_true",
                        help="only write the embedding cache outputs/<name>_emb.pt (used by propagate.py)")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    catalog, trn, val, test = load_data()
    ids = np.array([c["item_id"] for c in catalog])
    id2idx = {x: i for i, x in enumerate(ids)}
    labels = load_categories()
    lab2id = {p: i for i, p in enumerate(labels)}
    gold = [x["item_id"] for x in val]

    # 1) embeddings from the fine-tuned bi-encoder (cached)
    cache = OUT_DIR / f"{args.name}_emb.pt"
    if cache.exists():
        E = torch.load(cache)
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        enc = AutoModel.from_pretrained(args.model).to(device)
        E = {"item": encode(enc, tok, [item_text(c) for c in catalog], DOC_LEN, device),
             "label": encode(enc, tok, labels, DOC_LEN, device),
             **{s: encode_queries(enc, tok, xs, device) for s, xs in [("trn", trn), ("val", val), ("test", test)]}}
        torch.save(E, cache)
        del enc
    if args.embed_only:
        return
    A_hat = build_leaf_adj(labels)
    y_trn = torch.tensor([lab2id[x["category_path"]] for x in trn])
    y_val = torch.tensor([lab2id[x["category_path"]] for x in val])
    trn_items = torch.tensor([id2idx[x["item_id"]] for x in trn])
    val_items = torch.tensor([id2idx[x["item_id"]] for x in val])
    d = E["item"].shape[1]

    # 2) query and item classifiers, inner product vs label GCN (P5b)
    probs = {}
    for target, X_tr, X_val in [("query", E["trn"], E["val"]), ("item", E["item"][trn_items], E["item"][val_items])]:
        print(f"{target} classifier (validation, held out):")
        for kind in ("inner", "gcn"):
            set_seed()
            m = InnerProductClassifier(d, E["label"]) if kind == "inner" else GCNEnhancedClassifier(d, E["label"], A_hat)
            m = train_classifier(m, X_tr, y_trn, device)
            P = predict(m, X_val, device)
            report(f"{target}/{kind}", P, y_val)
            probs[(target, kind)] = (m, P)
    # pick the better kind per target on validation accuracy
    pick = {t: max(("inner", "gcn"), key=lambda k: (probs[(t, k)][1].argmax(1) == y_val).float().mean().item())
            for t in ("query", "item")}
    print(f"chosen: query={pick['query']}, item={pick['item']}")
    qm, im = probs[("query", pick["query"])][0], probs[("item", pick["item"])][0]
    Pq = {"val": predict(qm, E["val"], device), "test": predict(qm, E["test"], device)}
    Pd = predict(im, E["item"], device)
    Pd[trn_items] = F.one_hot(y_trn, len(labels)).float()  # known labels of training gold items
    Pq_oracle = F.one_hot(y_val, len(labels)).float()

    # 3) reranking signals on validation
    cands = np.load(args.cands)

    def cat_list(Pq_s, split):
        c = cands[split]
        s = np.concatenate([(Pq_s[i:i + 1000, None, :] * Pd[torch.from_numpy(c[i:i + 1000])]).sum(-1).numpy()
                            for i in range(0, len(c), 1000)])  # (n, 50)
        order = np.argsort(-s, axis=1, kind="stable")
        return np.take_along_axis(c, order, 1)[:, :TOP_K]

    base_val = [read_val(n) for n in args.base]

    def score(runs):
        return recall_at_k(ids[np.array(runs)].tolist(), gold)

    print(f"base ({' '.join(args.base)} @ {args.base_weights}) val R@10 = {score(fuse(base_val, args.base_weights)):.4f}")
    for tag, Pv in [("pred", Pq["val"]), ("oracle", Pq_oracle)]:
        cl = cat_list(Pv, "val")
        print(f"[{tag}] category list alone val R@10 = {score(cl):.4f}")
        for lam in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
            print(f"[{tag}] list lambda={lam:<4}  val R@10 = {score(fuse(base_val + [cl], args.base_weights + [lam])):.4f}")
        for gamma in (0.1, 0.25, 0.5, 1.0):
            fused = []
            for qi, lists in enumerate(zip(*base_val)):
                sc = defaultdict(float)
                for w, ranking in zip(args.base_weights, lists):
                    for r, dd in enumerate(ranking, start=1):
                        sc[dd] += w / r
                keys = list(sc)
                s = (Pv[qi][None, :] * Pd[torch.tensor(keys)]).sum(-1).numpy()
                fs = {k: sc[k] * (s[j] + 1e-6) ** gamma for j, k in enumerate(keys)}
                fused.append(sorted(keys, key=lambda k: -fs[k])[:TOP_K])
            print(f"[{tag}] scale gamma={gamma:<4} val R@10 = {score(fused):.4f}")

    # 4) outputs: the category list for ensemble.py, and probabilities for other fusions
    np.savez(OUT_DIR / f"{args.name}_val.npz", final=cat_list(Pq["val"], "val"))
    write_submission(OUT_DIR / f"{args.name}.csv", test, ids[cat_list(Pq["test"], "test")].tolist(), set(ids.tolist()))
    np.savez_compressed(OUT_DIR / f"{args.name}_probs.npz", query_test=Pq["test"].half().numpy(), item=Pd.half().numpy())


if __name__ == "__main__":
    main()
