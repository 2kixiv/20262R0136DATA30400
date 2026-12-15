"""Dense retrieval with a BERT bi-encoder (mean pooling, cosine similarity).

Item embedding  = encoder(title + store + features + description).
Query embedding = mean of the five L2-normalized review embeddings.
Used both zero-shot (--model google-bert/bert-base-uncased) and after fine-tuning (--model outputs/bert_ft).
Input lengths default to 256 tokens per item and 128 per review; the environment variables DOC_LEN and
REV_LEN change them (assignment P4c uses 512). Training and retrieval must use the same values.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from common import (OUT_DIR, TOP_K, amp, get_device, item_text, load_data, log_result,
                    recall_at_k, review_texts, set_seed, write_submission)

BASE_MODEL = "google-bert/bert-base-uncased"
DOC_LEN, REV_LEN = int(os.environ.get("DOC_LEN", 256)), int(os.environ.get("REV_LEN", 128))
N_REVIEWS = 5


def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def embed(model, tok, texts, max_len, device):
    """Mean-pooled, L2-normalized embeddings for one batch (keeps the graph for training)."""
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
    with amp(device):
        hidden = model(**enc).last_hidden_state
    return F.normalize(mean_pool(hidden.float(), enc["attention_mask"]), dim=-1)


def pool_reviews(review_embs):
    """(n * 5, d) review embeddings -> (n, d) query embeddings."""
    return F.normalize(review_embs.view(-1, N_REVIEWS, review_embs.shape[-1]).mean(1), dim=-1)


@torch.no_grad()
def encode(model, tok, texts, max_len, device, batch_size=128):
    model.eval()
    order = np.argsort([len(t) for t in texts])  # length bucketing -> less padding
    out = torch.empty(len(texts), model.config.hidden_size)
    for i in tqdm(range(0, len(texts), batch_size), desc=f"encode(max_len={max_len})"):
        idx = order[i:i + batch_size]
        out[idx] = embed(model, tok, [texts[j] for j in idx], max_len, device).cpu()
    return out


def encode_queries(model, tok, instances, device):
    texts = [t for inst in instances for t in review_texts(inst)]
    return pool_reviews(encode(model, tok, texts, REV_LEN, device))


def search(q_emb, d_emb, k=TOP_K, batch_size=1024):
    return torch.cat([(q_emb[i:i + batch_size] @ d_emb.T).topk(k, dim=1).indices
                      for i in range(0, len(q_emb), batch_size)]).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--name", default="dense_zeroshot")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    catalog, _, val, test = load_data()
    ids = np.array([c["item_id"] for c in catalog])

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)

    d_emb = encode(model, tok, [item_text(c) for c in catalog], DOC_LEN, device)

    val_top = search(encode_queries(model, tok, val, device), d_emb)
    log_result(args.name, recall_at_k(ids[val_top].tolist(), [x["item_id"] for x in val]))

    test_top = search(encode_queries(model, tok, test, device), d_emb)
    write_submission(OUT_DIR / f"{args.name}.csv", test, ids[test_top].tolist(), set(ids))


if __name__ == "__main__":
    main()
