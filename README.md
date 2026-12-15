# Which Product Are These Reviews About?

DATA304 final project (student ID 2021270653). Given five reviews of one unknown product, rank 10 items from a
50,000-item catalog. The metric is Recall@10. The final submission scores **0.7936** on Kaggle.

## Method

1. **Retrieve.** BM25 and a fine-tuned BERT bi-encoder each return 100 items. Weighted RRF merges them and keeps the top 50.
2. **Rerank.** Six cross-encoders score the 50 candidates: BERT, DeBERTa-v3-base and DeBERTa-v3-large, each trained on the 18,000-query split and on all 20,000 queries. Weighted RRF fuses their rankings.
3. **Propagate.** Each training item's embedding is mixed with the embeddings of its training reviews (one step of feature propagation on the query-item graph). Retrieval with these embeddings gives one more ranking, which is fused in.

The bi-encoder and cross-encoders are trained with a list-wise contrastive loss, hard negatives, and two rounds of self-training on test queries. No test labels are used.

## Results

| Step | Val Recall@10 | Kaggle Recall@10 |
|---|---|---|
| BM25 | 0.3795 | 0.4002 |
| BERT bi-encoder, zero-shot | 0.0310 | 0.0214 |
| BERT bi-encoder, learning-to-rank fine-tuning | 0.4525 | 0.4596 |
| Hybrid (BM25 + bi-encoder) | 0.5040 | 0.5163 |
| + cross-encoder reranking | 0.5915 | 0.6238 |
| + hard negatives, more epochs | 0.6300 | – |
| + self-training, two rounds | 0.6395 | 0.6787 |
| + 512-token input | 0.6610 | 0.6968 |
| + DeBERTa-v3-base | 0.6800 | 0.7334 |
| + ensemble with BERT | 0.6935 | 0.7356 |
| + models trained on all 20,000 queries | – | 0.7491 |
| + DeBERTa-v3-large | – | 0.7726 |
| + DeBERTa-v3-large on all 20,000 queries | – | 0.7812 |
| + feature propagation (**final**) | – | **0.7936** |

Validation is 2,000 training queries held out with seed 42. Models trained on all 20,000 queries have no held-out score. The DeBERTa-v3-large ensemble weight and the propagation settings were chosen with Kaggle scores. Ablations, unsuccessful attempts and run times are in [docs/experiments.md](docs/experiments.md).

## Reproduce

Use Python 3.10, 3.11 or 3.12. The pinned `transformers==4.41.0` does not install on newer versions.

Put the provided files in the repository root, or set `DATA_DIR=/path/to/data`:

```
catalog.json  train_gold.json  test_queries.json  category_taxonomy.txt
```

**Full pipeline**, from the provided data to `2021270653_final.csv`. It needs a 24 GB GPU and takes more than a day:

```bash
bash run_all.sh
```

**Exact submitted file** from the saved rankings, without training. A retrained model can differ slightly on another GPU, so use this to check the Kaggle score. It runs on a CPU in under a minute. Download [`intermediate.zip`](https://github.com/2kixiv/20262R0136DATA30400/releases/download/v1.0/intermediate.zip) first:

```bash
pip install -r requirements.txt
unzip intermediate.zip    # in the repository root; fills outputs/
bash run_fuse.sh
```

Set `PYTHON=/path/to/python` to choose an interpreter. Each run writes its test ranking to `outputs/<name>.csv` and its validation score to `outputs/val_results.tsv`. Seeds are fixed to 42.

On AWS SageMaker, clone the repository under `/home/ec2-user/SageMaker/` and run this in a notebook cell with the `conda_pytorch` kernel:

```python
import sys
!PYTHON={sys.executable} bash run_all.sh
```

## Files

```
run_all.sh               full pipeline (calls scripts/ in order)
run_fuse.sh              final fusion from the saved rankings
scripts/
  run.sh                 18,000-query split: retrieval, self-training, BERT and DeBERTa-v3-base
  run_full.sh            the same two cross-encoders on all 20,000 queries
  run_len.sh             longer bi-encoder input (called by run_large.sh)
  run_large.sh           DeBERTa-v3-large, 18,000-query split
  run_large_full.sh      DeBERTa-v3-large on all 20,000 queries, six-model ensemble
  run_prop.sh            feature propagation, final submission
src/
  common.py              data loading, text cleaning, metric, submission writer
  bm25.py                BM25 retrieval
  dense.py               bi-encoder retrieval
  finetune.py            bi-encoder training
  hybrid.py              weighted RRF of BM25 and the bi-encoder
  pseudo.py              pseudo labels for self-training
  rerank.py              cross-encoder training and reranking
  ensemble.py            weighted RRF of finished runs
  category.py            bi-encoder embeddings for propagation; category classifiers (not used)
  propagate.py           feature propagation on the query-item graph
experiments/             not part of the final pipeline
  review_match.py        BM25 between query reviews and training reviews
  gat_check.py           GAT and GCN label graphs for category prediction
  case_study.py          validation error analysis
docs/experiments.md      ablations and detailed results
```

## Pretrained models

- [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased): pretrained on BookCorpus and English Wikipedia.
- [`microsoft/deberta-v3-base`](https://huggingface.co/microsoft/deberta-v3-base) and [`microsoft/deberta-v3-large`](https://huggingface.co/microsoft/deberta-v3-large): pretrained on Wikipedia, BookCorpus, CC-News, Stories and OpenWebText (DeBERTaV3 paper, Section 4.1 and Appendix A.2).

None of them was fine-tuned on Amazon product data. The web text used for DeBERTa-v3 may contain some product pages. The pipeline calls no external LLM API.
