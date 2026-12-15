"""Second stage: cross-encoder reranking of the hybrid candidates (lecture 11, assignment P4b).

[CLS] five reviews [SEP] item text [SEP] -> encoder -> linear -> relevance score, so reviews and item
attend to each other token by token. The encoder is bert-base by default; `--model` swaps in another
pre-trained encoder (e.g. microsoft/deberta-v3-base, pre-trained only on general text). Trained with the same list-wise contrastive loss as the
bi-encoder: each group is the gold item plus negatives sampled from the hybrid candidates of the
training query. At inference the top-`depth` hybrid candidates are rescored, and the cross-encoder
ranking is fused with the hybrid ranking by weighted RRF (beta chosen on validation; beta = 1 is the
cross-encoder alone).

Optional self-training (--pseudo, lecture 6 / P2c): confidently pseudo-labelled test queries
(pseudo.py) join the training queries, with negatives from their own test candidates and the
loss scaled by their weight.
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import (OUT_DIR, SEED, amp, get_device, item_text, load_data, load_pseudo, log_result,
                    recall_at_k, review_texts, set_seed, write_submission)
from dense import BASE_MODEL
from hybrid import ALPHAS, rrf


def query_text(inst):
    return " ".join(review_texts(inst))


def score(model, tok, queries, docs, max_len, device):
    enc = tok(queries, docs, padding=True, truncation="longest_first", max_length=max_len,
              return_tensors="pt").to(device)
    with amp(device):
        return model(**enc).logits.squeeze(-1).float()


def train(model, tok, trn, cands, gold, docs, args, device):
    rng = np.random.RandomState(SEED)
    steps = args.epochs * (len(trn) // args.batch_q)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    target = torch.zeros(args.batch_q, dtype=torch.long, device=device)  # gold is first in each group
    model.train()
    step = 0
    for epoch in range(args.epochs):
        perm = rng.permutation(len(trn))
        bar = tqdm(range(0, len(perm) - args.batch_q + 1, args.batch_q), desc=f"epoch {epoch + 1}/{args.epochs}")
        for start in bar:
            queries, items = [], []
            batch = perm[start:start + args.batch_q]
            for i in batch:
                negs = [d for d in cands[i, :args.neg_depth] if d != gold[i]]
                negs = rng.choice(negs, args.group - 1, replace=False)
                queries += [query_text(trn[i])] * args.group
                items += [docs[gold[i]]] + [docs[d] for d in negs]
            logits = score(model, tok, queries, items, args.max_len, device).view(args.batch_q, args.group)
            w = torch.tensor([trn[i].get("weight", 1.0) for i in batch], device=device)
            loss = (F.cross_entropy(logits, target, reduction="none") * w).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            bar.set_postfix(loss=f"{loss.item():.4f}")
            step += 1
            if step >= steps:
                return


@torch.no_grad()
def rerank(model, tok, insts, cands, docs, args, device, batch_size=256):
    """Return the top-`depth` candidates of each query reordered by cross-encoder score."""
    model.eval()
    cands = cands[:, :args.depth]
    texts = [query_text(x) for x in insts]
    pairs = [(i, d) for i in range(len(insts)) for d in cands[i]]
    out = []
    for start in tqdm(range(0, len(pairs), batch_size), desc="rerank"):
        chunk = pairs[start:start + batch_size]
        out.append(score(model, tok, [texts[i] for i, _ in chunk], [docs[d] for _, d in chunk],
                         args.max_len, device).cpu())
    scores = torch.cat(out).view(len(insts), args.depth)
    order = torch.argsort(scores, dim=1, descending=True, stable=True).numpy()
    return np.take_along_axis(cands, order, axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cands", default=str(OUT_DIR / "hybrid_cands.npz"))
    parser.add_argument("--model", default=BASE_MODEL, help="initial weights, or a trained reranker with --skip_train")
    parser.add_argument("--out", default=str(OUT_DIR / "reranker"))
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_q", type=int, default=4, help="queries per step")
    parser.add_argument("--group", type=int, default=8, help="gold item + (group - 1) negatives")
    parser.add_argument("--neg_depth", type=int, default=30, help="negatives are sampled from this many candidates")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=384)
    parser.add_argument("--depth", type=int, default=50, help="hybrid candidates rescored per query")
    parser.add_argument("--name", default="rerank")
    parser.add_argument("--skip_test", action="store_true", help="validation only (no test predictions)")
    parser.add_argument("--pseudo", default="", help="pseudo labels for test queries (pseudo.py)")
    parser.add_argument("--max_steps", type=int, default=0, help="debug: stop training after N steps")
    parser.add_argument("--infer_bs", type=int, default=256, help="pairs per inference batch (memory only)")
    parser.add_argument("--beta", type=float, default=None, help="fixed cross-encoder weight (default: chosen on validation)")
    parser.add_argument("--grad_ckpt", action="store_true",
                        help="gradient checkpointing: same gradients, less GPU memory, slower")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    catalog, trn, val, test = load_data()
    ids = np.array([c["item_id"] for c in catalog])
    id2idx = {x: i for i, x in enumerate(ids)}
    docs = [item_text(c) for c in catalog]
    cands = np.load(args.cands)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)
    if args.grad_ckpt and not args.skip_train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not args.skip_train:
        trn_cands = cands["trn"]
        if args.pseudo:
            pseudo, rows = load_pseudo(args.pseudo, test)
            print(f"self-training: {len(pseudo)} pseudo-labelled test queries added")
            trn, trn_cands = trn + pseudo, np.concatenate([trn_cands, cands["test"][rows]])
        train(model, tok, trn, trn_cands, [id2idx[x["item_id"]] for x in trn], docs, args, device)
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        print(f"saved reranker to {args.out}")

    gold = [x["item_id"] for x in val]
    hybrid_val = cands["val"][:, :args.depth]
    ce_val = rerank(model, tok, val, cands["val"], docs, args, device, args.infer_bs)
    scores = {b: recall_at_k(ids[rrf(ce_val, hybrid_val, b)].tolist(), gold) for b in ALPHAS}
    for b, r in scores.items():
        print(f"beta={b:.1f}  val Recall@10={r:.4f}")
    best = max(ALPHAS, key=scores.get) if args.beta is None else args.beta
    print(f"{'best' if args.beta is None else 'fixed'} beta = {best}")
    log_result(f"{args.name}_ce_only", scores[1.0])
    log_result(f"{args.name}(beta={best})", scores.get(best, recall_at_k(ids[rrf(ce_val, hybrid_val, best)].tolist(), gold)))
    # Validation rankings (catalog indices) for error analysis / case studies.
    np.savez(OUT_DIR / f"{args.name}_val.npz", hybrid=hybrid_val, ce=ce_val, final=rrf(ce_val, hybrid_val, best))

    if args.skip_test:
        return
    ce_test = rerank(model, tok, test, cands["test"], docs, args, device, args.infer_bs)
    test_top = rrf(ce_test, cands["test"][:, :args.depth], best)
    write_submission(OUT_DIR / f"{args.name}.csv", test, ids[test_top].tolist(), set(ids))


if __name__ == "__main__":
    main()
