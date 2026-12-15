"""Feature propagation over the query-item graph (lecture 13: GNN on a user-item graph; P5 feature propagation).

Each labelled training query (five reviews) is linked to its gold item. One propagation step mixes an item's
embedding with the embeddings of the queries linked to it:
    h'_d = normalize(h_d + lam * mean_{q in N(d)} h_q)
so an item that already has reviews in the training data is represented partly by those reviews, which are
closer to a new review query than the item text is. Items with no link keep h_d. Embeddings are those of the
fine-tuned bi-encoder (outputs/category_emb.pt, written by category.py); no training is done.
Retrieval with the propagated items gives a ranked list that is added to an existing run by weighted RRF.

Validation: links come from the 18,000 training-split queries only. Validation golds are never training items,
so validation can only show the harm of the added list (displaced answers), not its gain on test queries whose
answer is a training item (about 39%; see report). Test: links come from all 20,000 training queries.
Usage: python src/propagate.py                       (on the machine with outputs/category_emb.pt: writes prop runs)
       python src/propagate.py --fuse_only --lam 1 --w 0.2   (fuses outputs/prop_lam1.csv into --base_test)
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from common import OUT_DIR, TOP_K, load_data, recall_at_k, write_submission
from ensemble import fuse, read_submission, read_val


def propagate(item, q_emb, q_items, lam):
    agg = torch.zeros_like(item).index_add_(0, q_items, q_emb)
    deg = torch.zeros(len(item)).index_add_(0, q_items, torch.ones(len(q_items)))
    linked = deg > 0
    out = item.clone()
    out[linked] = F.normalize(item[linked] + lam * agg[linked] / deg[linked, None], dim=-1)
    return out


def retrieve(q, items, k=TOP_K, bs=2048):
    return torch.cat([(q[i:i + bs] @ items.T).topk(k, dim=1).indices for i in range(0, len(q), bs)]).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lams", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--weights", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5])
    parser.add_argument("--base_val", nargs="+", default=["rerank_st3_debL", "rerank_st3_deb", "rerank_st3_l512"])
    parser.add_argument("--base_val_w", nargs="+", type=float, default=[0.8, 0.1, 0.1])
    parser.add_argument("--fuse_only", action="store_true")
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--w", type=float, default=0.2, help="weight of the propagated list (base run has weight 1)")
    parser.add_argument("--base_test", default="ensemble5_L05")
    parser.add_argument("--train_only", action="store_true",
                        help="keep only training gold items in the propagated list (the items propagation changed)")
    args = parser.parse_args()

    catalog, trn, val, test = load_data()
    ids = np.array([c["item_id"] for c in catalog])
    id2idx = {x: i for i, x in enumerate(ids)}
    valid = set(ids.tolist())

    if args.fuse_only:
        name = f"prop_lam{args.lam:g}"
        base = read_submission(OUT_DIR / f"{args.base_test}.csv", test)
        prop = read_submission(OUT_DIR / f"{name}.csv", test)
        if args.train_only:
            linked = {x["item_id"] for x in trn + val}
            prop = [[d for d in row if d in linked] for row in prop]
            name += "_trainonly"
        fused = fuse([base, prop], [1.0, args.w])
        changed = np.mean([a != b for a, b in zip(base, fused)])
        print(f"{name} w={args.w:g}: test queries whose top-10 changed {changed:.3f}")
        write_submission(OUT_DIR / f"{args.base_test}_{name}_w{args.w:g}.csv", test, fused, valid)
        return

    E = torch.load(OUT_DIR / "category_emb.pt")
    item = E["item"].float()
    trn_items = torch.tensor([id2idx[x["item_id"]] for x in trn])
    val_items = torch.tensor([id2idx[x["item_id"]] for x in val])
    trn_set = set(trn_items.tolist())
    gold = [x["item_id"] for x in val]

    base_val = fuse([read_val(n) for n in args.base_val], args.base_val_w)
    print(f"base val R@10 {recall_at_k(ids[np.array(base_val)].tolist(), gold):.4f}")
    print(f"dense (no propagation) val R@10 {recall_at_k(ids[retrieve(E['val'].float(), item)].tolist(), gold):.4f}")
    for lam in args.lams:
        pv = retrieve(E["val"].float(), propagate(item, E["trn"].float(), trn_items, lam))
        share = np.mean([d in trn_set for row in pv for d in row])
        line = f"lam={lam:g}: prop val R@10 {recall_at_k(ids[pv].tolist(), gold):.4f}, training items in its top-10 {share:.3f}"
        for w in args.weights:
            fv = fuse([base_val, pv], [1.0, w])
            line += f" | w={w:g} {recall_at_k(ids[np.array(fv)].tolist(), gold):.4f}"
        print(line)

        q_all = torch.cat([E["trn"], E["val"]]).float()
        pt = retrieve(E["test"].float(), propagate(item, q_all, torch.cat([trn_items, val_items]), lam))
        all_set = trn_set | set(val_items.tolist())
        print(f"  test: training items in prop top-10 {np.mean([d in all_set for row in pt for d in row]):.3f}, "
              f"in prop top-1 {np.mean([row[0] in all_set for row in pt]):.3f}")
        write_submission(OUT_DIR / f"prop_lam{lam:g}.csv", test, [ids[r].tolist() for r in pt], set(ids.tolist()))


if __name__ == "__main__":
    main()
