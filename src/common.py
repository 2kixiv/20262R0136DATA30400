"""Shared utilities: seeding, data loading, text preparation, evaluation, submission I/O."""
import contextlib
import csv
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch

SEED = 42
STUDENT_ID = "2021270653"
TOP_K = 10
N_VAL = 2000  # train instances held out for local Recall@10

ROOT = Path(__file__).resolve().parent.parent  # repository root
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT))
OUT_DIR = Path(os.environ.get("OUT_DIR", ROOT / "outputs"))


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp(device):
    """bf16 autocast on CUDA (L4 supports bf16); full precision elsewhere."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def load_json(name):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


_NOISE = re.compile(r"\[\[VIDEOID:[^\]]*\]\]|<[^>]+>")


def clean(text):
    """Drop video placeholders and HTML tags, collapse whitespace."""
    return " ".join(_NOISE.sub(" ", text).split())


def item_text(item):
    return clean(" ".join([item["title"], item["store"], item["features"], item["description"]]))


def review_texts(instance):
    return [clean(r["text"]) for r in instance["reviews"]]


def load_categories():
    """The 500 category paths (leaf categories) in category_taxonomy.txt, in file order."""
    with open(DATA_DIR / "category_taxonomy.txt", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_data():
    """Return catalog, train split, validation split (held-out train), test queries.

    With FULL_TRAIN=1 the training split is all 20,000 instances (the 18,000 followed by the
    2,000 validation instances), for a final model that has also seen the validation products.
    Validation scores are then no longer held out, so fixed hyperparameters must be passed in
    (hybrid.py --alpha, rerank.py --beta) instead of being chosen on validation.
    """
    catalog = load_json("catalog.json")
    train = load_json("train_gold.json")
    test = load_json("test_queries.json")
    perm = np.random.RandomState(SEED).permutation(len(train))
    val = [train[i] for i in perm[:N_VAL]]
    trn = [train[i] for i in perm[N_VAL:]]
    if os.environ.get("FULL_TRAIN") == "1":
        trn = trn + val
    return catalog, trn, val, test


def load_pseudo(path, test):
    """Self-training (lecture 6, P2c): test instances with a pseudo label written by pseudo.py.

    Returns (instances, test_rows). Each instance is a copy of the test query with `item_id` set
    to its pseudo label and `weight` scaling its loss (confidence-weighted pseudo labels,
    lecture 15); `test_rows` are their rows in test order (to look up saved candidates).
    """
    with open(path, encoding="utf-8") as f:
        labels = json.load(f)
    insts, rows = [], []
    for r, x in enumerate(test):
        if x["query_id"] in labels:
            item_id, w = labels[x["query_id"]]
            insts.append(dict(x, item_id=item_id, weight=w))
            rows.append(r)
    return insts, np.array(rows, dtype=int)


def recall_at_k(ranked_ids, gold_ids, k=TOP_K):
    return float(np.mean([g in r[:k] for r, g in zip(ranked_ids, gold_ids)]))


def log_result(name, recall):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "val_results.tsv", "a", encoding="utf-8") as f:
        f.write(f"{name}\t{recall:.4f}\n")
    print(f"[{name}] validation Recall@{TOP_K} = {recall:.4f}")


def write_submission(path, test, ranked_ids, catalog_ids):
    """Kaggle format: query_id,item_id_1..item_id_10 in the original test order."""
    assert len(ranked_ids) == len(test)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)])
        for inst, ids in zip(test, ranked_ids):
            ids = list(ids)[:TOP_K]
            assert len(set(ids)) == TOP_K and all(i in catalog_ids for i in ids)
            writer.writerow([inst["query_id"]] + ids)
    print(f"Saved {len(test):,} predictions to {path}")
