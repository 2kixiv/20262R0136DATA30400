"""Fine-tune the BERT bi-encoder with learning-to-rank (list-wise contrastive / InfoNCE loss).

For each (5 reviews, gold item) pair in a batch, the other items in the batch are negatives
(in-batch negatives). Loss = cross-entropy over cosine similarities / tau.

Optional aspect MTL (lecture 11, user-interested aspects): a linear head predicts the product
category from both the query and the item embedding, and its cross-entropy is added to the
ranking loss with weight --aspect_weight. The head is dropped after training, so retrieval
cost does not change.
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from common import (OUT_DIR, SEED, get_device, item_text, load_categories, load_data, review_texts,
                    set_seed)
from dense import BASE_MODEL, DOC_LEN, REV_LEN, embed, pool_reviews


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--out", default=str(OUT_DIR / "bert_ft"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--grad_ckpt", action="store_true",
                        help="gradient checkpointing: fits bert-large with batch 32 on a 24GB GPU")
    parser.add_argument("--aspect_weight", type=float, default=0.0,
                        help="weight of the category-classification loss (0 = ranking loss only)")
    parser.add_argument("--head_lr", type=float, default=1e-3, help="learning rate of the category head")
    parser.add_argument("--max_steps", type=int, default=0, help="debug: stop after N steps (0 = full)")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    catalog, trn, _, _ = load_data()
    id2text = {c["item_id"]: item_text(c) for c in catalog}

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    loader = DataLoader(trn, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        collate_fn=lambda b: b, generator=torch.Generator().manual_seed(SEED))
    total = args.epochs * len(loader)
    groups = [{"params": model.parameters(), "lr": args.lr}]
    if args.aspect_weight > 0:
        cat2idx = {c: i for i, c in enumerate(load_categories())}
        head = nn.Linear(model.config.hidden_size, len(cat2idx)).to(device)
        groups.append({"params": head.parameters(), "lr": args.head_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)

    step = 0
    for epoch in range(args.epochs):
        model.train()
        bar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        for batch in bar:
            reviews = [t for inst in batch for t in review_texts(inst)]
            items = [id2text[inst["item_id"]] for inst in batch]
            q = pool_reviews(embed(model, tok, reviews, REV_LEN, device))
            d = embed(model, tok, items, DOC_LEN, device)
            logits = q @ d.T / args.tau
            loss = F.cross_entropy(logits, torch.arange(len(batch), device=device))
            postfix = {"rank": f"{loss.item():.4f}"}
            if args.aspect_weight > 0:
                y = torch.tensor([cat2idx[inst["category_path"]] for inst in batch], device=device)
                aspect = (F.cross_entropy(head(q), y) + F.cross_entropy(head(d), y)) / 2
                loss = loss + args.aspect_weight * aspect
                postfix["aspect"] = f"{aspect.item():.4f}"

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            bar.set_postfix(postfix)
            step += 1
            if args.max_steps and step >= args.max_steps:
                break

        # Save every epoch (SageMaker: keep outputs under /home/ec2-user/SageMaker).
        Path(args.out).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        print(f"saved checkpoint to {args.out} (epoch {epoch + 1})")
        if args.max_steps and step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
