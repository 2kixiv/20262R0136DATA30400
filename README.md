# Which Product Are These Reviews About? (DATA304 Final Project)

Given five reviews of one unknown product, rank 10 product IDs from a 50,000-item catalog.
Metric: Recall@10.

## Methods

Final submission: **BM25 + fine-tuned bi-encoder (hybrid, weighted RRF) → cross-encoder reranking**, with the bi-encoder trained for 4 epochs with hard negatives, the cross-encoder trained on its candidates, and both stages retrained twice with confidence-weighted pseudo labels for test queries (two rounds of self-training), with the cross-encoder reading 512 tokens and its backbone swapped from BERT to DeBERTa-v3-base, fused with the BERT-512 ranking by weighted RRF (`ensemble_deb_l512`). The final file adds the same pair retrained on all 20,000 training instances with longer bi-encoder inputs (`run_full.sh`) and a DeBERTa-v3-large cross-encoder trained on the 18k split (`run_large.sh`) and on all 20,000 instances (`run_large_full.sh`), fused by weighted RRF (`ensemble6`, Kaggle 0.7812). Last, one step of feature propagation over the query–item graph of the training data (lecture 13, assignment P5) mixes each training item's embedding with the embeddings of the review queries linked to it; retrieval with these item embeddings gives one more ranked list, fused in by weighted RRF (`run_prop.sh`, Kaggle **0.7936**). This list targets test answers that are training items; validation answers never are, so validation shows only its cost.

| Script | Method | Val Recall@10 | Kaggle Recall@10 |
|---|---|---|---|
| `bm25.py` | BM25 (k1=1.5, b=0.75). Document = title + store + features + description; query = five reviews concatenated | 0.3795 | 0.4002 |
| `dense.py` (zero-shot) | BERT bi-encoder, mean pooling, cosine. Query = mean of the five review embeddings | 0.0310 | 0.0214 |
| `finetune.py` + `dense.py` | Same bi-encoder fine-tuned with learning-to-rank: list-wise contrastive (InfoNCE) loss, in-batch negatives, tau=0.05 (2 epochs, batch 32, lr 2e-5) | 0.4525 | 0.4596 |
| `hybrid.py` | Hybrid retriever: weighted reciprocal rank fusion of BM25 and the fine-tuned bi-encoder, score(d) = α/rank_BM25(d) + (1−α)/rank_dense(d) over each retriever's top 100; α = 0.4 chosen on validation | 0.5040 | 0.5163 |
| `rerank.py` | Cross-encoder reranking (multi-stage): `[CLS] reviews [SEP] item [SEP]` BERT scores the hybrid top 50; trained with the list-wise contrastive loss on groups of the gold item + 7 negatives sampled from the hybrid candidates of each training query (1 epoch, 384 tokens); final ranking = weighted RRF of the cross-encoder and hybrid rankings, β = 0.6 chosen on validation | 0.5915 | 0.6238 |
| `finetune.py --epochs 4 --hard_negs 1` + `dense.py` | Stronger bi-encoder: 4 epochs, and each query also gets 1 hard negative sampled from its top-30 hybrid candidates (gold excluded), in the same softmax as the in-batch negatives | 0.5185 | – |
| `hybrid.py` (stronger bi-encoder) | Same fusion with the stronger bi-encoder, α = 0.4 | 0.5520 | – |
| `rerank.py --skip_train` | The first cross-encoder (not retrained) reranks the new hybrid top 50, β = 0.4 | 0.6140 | – |
| `rerank.py --neg_depth 50` | Cross-encoder retrained on the new hybrid candidates, negatives sampled from the top 50; reranks the new hybrid top 50, β = 0.6 | 0.6300 | – |
| `pseudo.py` + `finetune.py --pseudo` + `dense.py` | Self-training: 5,141 test queries whose final and hybrid top-1 agree get that item as a pseudo label, weighted 0.597 (the rule's top-1 precision on validation); the stronger bi-encoder is retrained with them | 0.5325 | – |
| `hybrid.py` (self-trained bi-encoder) | Same fusion, α = 0.3 | 0.5655 | – |
| `rerank.py --pseudo` | Cross-encoder retrained on the self-trained hybrid candidates with the pseudo-labelled queries added; β = 0.8 | 0.6330 | – |
| `pseudo.py` (round 2) + `finetune.py --pseudo` + `dense.py` | Self-training round 2: new pseudo labels from the round-1 final and hybrid rankings (4,634 test queries, weight 0.666); the bi-encoder is retrained from bert-base with them | 0.5335 | – |
| `hybrid.py` (round-2 bi-encoder) | Same fusion, α = 0.3 | 0.5630 | – |
| `rerank.py --pseudo` (round 2) | Cross-encoder retrained from bert-base on the round-2 hybrid candidates with the round-2 pseudo labels; β = 0.7 | 0.6395 | 0.6787 |
| `rerank.py --pseudo --max_len 512` | The same cross-encoder with 512 input tokens instead of 384 (384 tokens cut 87% of review–item pairs); β = 0.6 | 0.6610 | 0.6968 |
| `rerank.py --model microsoft/deberta-v3-base --grad_ckpt --infer_bs 64` | The same 512-token recipe with a DeBERTa-v3-base cross-encoder instead of BERT; β = 0.9 (cross-encoder alone 0.6780) | 0.6800 | 0.7334 |
| `ensemble.py` | Weighted RRF of the DeBERTa and BERT-512 final top-10 rankings, score(d) = w/rank_DeBERTa(d) + (1−w)/rank_BERT(d); w = 0.5 chosen on validation | 0.6935 | 0.7356 |
| `ensemble.py --demote 0.1` | Weighted RRF of six runs (DeBERTa 0.3, BERT-512 0.3; round-2, round-1 and no-self-training cross-encoders and the round-2 hybrid 0.1 each); the fused score of every training gold item is multiplied by 0.1 | 0.7370 | 0.6526 |
| `ensemble.py --demote 0` | The same six-run fusion with training gold items removed | 0.7480 | 0.4572 |
| `run_len.sh` (`DOC_LEN=512 REV_LEN=256`) | Stage 1 only: the bi-encoder reads 512 tokens per item and 256 per review instead of 256/128 (which cut 52% of items and 22% of reviews); candidate Recall@50 0.8080 → 0.8160 (same L4 GPU) | 0.5695 (hybrid) | – |
| `run_full.sh` (pair) | The DeBERTa + BERT-512 pipeline retrained on all 20,000 training instances (validation included) with the longer bi-encoder inputs; α, β and w fixed to the values above | not held out | 0.7408 |
| `run_full.sh` (`ensemble4_full_18k`) | Equal-weight RRF of the two full-data rerankers and the two 18k rerankers above | not held out | 0.7491 |
| `run_large.sh` (`rerank_st3_debL`) | The DeBERTa-v3-base reranker recipe with a DeBERTa-v3-large backbone (lr 1e-5) on the 512/256-token stage-1 candidates, 18k split; β = 0.9 (cross-encoder alone 0.7210) | 0.7220 | 0.7668 |
| `ensemble.py` (large + 18k pair) | Weighted RRF of DeBERTa-large (w) and the 18k DeBERTa-base + BERT-512 pair ((1−w)/2 each); w = 0.8 best on validation (w = 0.5: 0.7240) | 0.7305 | – |
| `category.py` | Assignment P5b category classification (inner-product vs label-GCN classifier over the leaf graph) of queries and items from bi-encoder embeddings; the category match p_q · p_d rescales the fused RRF scores of the 18k rerankers. Validation accuracy: query 0.629 (GCN 0.616), item 0.749 (GCN 0.727); with the gold query category (oracle) 0.7435 | 0.7305 (no gain over 0.7305) | – |
| `run_large.sh` (`ensemble5_L08`) | DeBERTa-large 0.8 + the four base rerankers (18k and full) 0.05 each | not held out | 0.7704 |
| `run_large.sh` (`ensemble5_L05`) | DeBERTa-large 0.5 + the four base rerankers 0.125 each | not held out | 0.7726 |
| `propagate.py` (λ 1, w 0.2 / 0.5 / 1.0) | Query–item graph feature propagation: h'_d = normalize(h_d + λ · mean of the linked training-query embeddings); retrieval with the propagated items fused into `ensemble5_L05` (weight 1) with weight w. Validation (links from the 18k split only; validation answers are never linked items, so only the cost shows): 0.7305 → 0.7220 / 0.7010 / – | 0.7220 / 0.7010 / – | 0.7832 / 0.7892 / 0.7858 |
| `propagate.py --train_only` (λ 1, w 0.5) | Same, keeping only linked (training) items in the propagated list | – | 0.7883 |
| `propagate.py` on `ensemble5_L05` (λ 2, w 0.5) | `ensemble5_L05` + propagated list (λ 2, w 0.5). Neighbours: λ 2 w 0.4 0.7909, λ 2 w 0.6 0.7889, λ 3 w 0.5 0.7907, λ 5 w 0.5 0.7888 | 0.6950 (cost only) | 0.7904 |
| `run_large_full.sh` (`ensemble6`) | DeBERTa-large retrained on all 20,000 instances (lr 1e-5, β 0.9 fixed); weighted RRF of both DeBERTa-large rerankers (0.25 each) and the four base rerankers (0.125 each) | not held out | 0.7812 |
| `run_prop.sh` (λ 2, w 0.5) | **Final**: `ensemble6` + propagated list (λ 2, w 0.5) | not held out | **0.7936** |

Hybrid α sweep on validation (α = 1 is BM25 alone, α = 0 is the fine-tuned bi-encoder alone):

| α | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Val R@10 | 0.4525 | 0.4880 | 0.4965 | 0.5035 | **0.5040** | 0.5000 | 0.4925 | 0.4785 | 0.4520 | 0.4295 | 0.3795 |

Cross-encoder reranking depth (the same trained reranker; hybrid Recall@depth is the ceiling for Recall@10):

| Depth | Hybrid Recall@depth | Cross-encoder alone | Fused (best β) |
|---|---|---|---|
| 30 | 0.6900 | 0.5640 | 0.5805 (β=0.7) |
| 50 | 0.7725 | 0.5670 | **0.5915** (β=0.6) |

DeBERTa-v3-large (18k split, 512/256-token stage-1 candidates, same model and run, fused with the hybrid ranking at β = 0.8): depth 50 gives 0.7220 and depth 100 gives 0.7410. The hybrid Recall@depth is 0.8160 and 0.8895. Depth 100 recovers 46% of the correct items at ranks 51-100 and loses a few at ranks 1-50 (hit rate 0.885 to 0.866). It is measured on validation only; the final submission uses depth 50.

β sweep on validation at depth 50 (β = 1 is the cross-encoder alone, β = 0 is the hybrid ranking):

| β | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Val R@10 | 0.5040 | 0.5640 | 0.5790 | 0.5875 | 0.5905 | 0.5905 | **0.5915** | 0.5890 | 0.5850 | 0.5805 | 0.5670 |

β sweep at depth 30:

| β | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Val R@10 | 0.5040 | 0.5505 | 0.5640 | 0.5675 | 0.5705 | 0.5735 | 0.5760 | 0.5805 | 0.5765 | 0.5750 | 0.5640 |

Model-size ablation with [`google-bert/bert-large-uncased`](https://huggingface.co/google-bert/bert-large-uncased) (same pretraining data as bert-base):

| Model | Zero-shot | Fine-tuned | Fine-tuning setup |
|---|---|---|---|
| bert-base-uncased | 0.0310 | **0.4525** | 2 epochs, batch 32, lr 2e-5 (about 6 min/epoch) |
| bert-large-uncased | 0.0230 | 0.3985 | 2 epochs, batch 32, lr 1e-5, `--grad_ckpt` (about 25 min/epoch) |

The larger model did not help with 18,000 training pairs and two epochs.

Bi-encoder strengthening (`finetune.py --epochs 4 [--hard_negs 1]`; hard negatives come from `outputs/hybrid_cands.npz` of the first hybrid run). The reranker is not retrained; it reranks each variant's hybrid top 50:

| Bi-encoder | Dense | Hybrid (best α) | Hybrid Recall@50 | Cross-encoder alone | Final (best β) |
|---|---|---|---|---|---|
| 2 epochs, in-batch negatives | 0.4525 | 0.5040 (α=0.4) | 0.7725 | 0.5670 | 0.5915 (β=0.6) |
| 4 epochs | 0.4775 | 0.5230 (α=0.3) | 0.8050 | 0.5760 | 0.6080 (β=0.5) |
| 4 epochs + 1 hard negative per query | **0.5185** | **0.5520** (α=0.4) | 0.8045 | 0.5720 | **0.6140** (β=0.4) |

Hard negatives mostly move the gold item up inside the candidate list (Recall@50 is unchanged), so the gain shrinks after reranking.
Cross-encoder retrained on the stronger hybrid's candidates (same loss and settings; only the training candidates and `--neg_depth` change):

| Reranker trained on | `--neg_depth` | Cross-encoder alone | Final (best β) |
|---|---|---|---|
| first hybrid (not retrained) | 30 | 0.5720 | 0.6140 (β=0.4) |
| stronger hybrid | 30 | 0.6000 | 0.6290 (β=0.6) |
| stronger hybrid | 50 | **0.6050** | **0.6300** (β=0.6) |

Matching the training candidates to the candidates being reranked gives most of the gain; sampling negatives from the full top 50 adds 0.1 points.
Training the final reranker for 2 epochs instead of 1 (`--epochs 2`) raised the cross-encoder alone to 0.6105 but lowered the fused score to 0.6280 (β=0.6), so the final pipeline keeps 1 epoch.
A second round of hard-negative mining did not help. Here the bi-encoder was retrained from bert-base for 4 epochs, with negatives drawn from the stronger hybrid's train candidates (`--cands outputs/hybrid_e4hn_cands.npz`), and the reranker was retrained on its candidates. Results fell everywhere: dense 0.4775, hybrid 0.5285 (α=0.3), Recall@50 0.7960, final 0.6145 (β=0.8). These harder negatives likely include near-duplicates of the gold item, so the final pipeline keeps one round.
A larger reranker group, the gold item plus 15 negatives (`--group 16`) instead of 7, gave the same result: cross-encoder alone 0.6045, final 0.6290 (β=0.6), against 0.6050 / 0.6300 with 7 negatives. Training took about 55 min instead of 28, so the final pipeline keeps `--group 8`.

Self-training (`pseudo.py`, then `--pseudo outputs/pseudo.json` for `finetune.py` and `rerank.py`). The assignment allows training on the test reviews; no test labels are used. A test query gets a pseudo label only when the final top-1 equals the hybrid top-1: 26.1% of validation queries pass this rule with top-1 precision 0.597 (0.302 over all queries), and 5,141 of 19,858 test queries pass it. Every pseudo label's loss is multiplied by 0.597, so a wrong label counts less than a real one (a soft, confidence-weighted label). Pseudo-labelled queries take their negatives from their own test candidates.

| Setting | Dense | Hybrid (best α) | Hybrid Recall@50 | Cross-encoder alone | Final (best β) |
|---|---|---|---|---|---|
| no self-training | 0.5185 | 0.5520 (α=0.4) | 0.8045 | 0.6050 | 0.6300 (β=0.6) |
| reranker only (stage 1 unchanged) | 0.5185 | 0.5520 (α=0.4) | 0.8045 | 0.6150 | 0.6300 (β=0.6) |
| bi-encoder and reranker | 0.5325 | **0.5655** (α=0.3) | **0.8120** | 0.6180 | 0.6330 (β=0.8) |
| round 2 (both stages, new pseudo labels) | **0.5335** | 0.5630 (α=0.3) | 0.8080 | 0.6150 | **0.6395** (β=0.7) |

Retraining only the reranker improved the cross-encoder but not the fused ranking. Retraining the bi-encoder too improved every stage.
Round 2 builds new pseudo labels from the round-1 final (`rerank_st2`) and hybrid (`hybrid_st`) rankings with the same rule: 20.6% of validation queries pass it with top-1 precision 0.666, and 4,634 test queries get a label (weight 0.666). Both models are retrained from bert-base with the round-1 recipe. The first stage stayed about the same (hybrid 0.5630 vs 0.5655), but the final ranking rose to 0.6395 (+0.65%p, 13 validation queries).

To reproduce the 4-epoch row: `python finetune.py --epochs 4 --out outputs/bert_ft_e4 && python hybrid.py --model outputs/bert_ft_e4 --name hybrid_e4 && python rerank.py --skip_train --model outputs/reranker --cands outputs/hybrid_e4_cands.npz --name rerank_e4 --skip_test`.

Aspect multi-task ablation (`finetune.py --aspect_weight λ`): a linear head predicts the product category
(500 leaves of `category_taxonomy.txt`) from both the query and the item embedding, and λ times its
cross-entropy is added to the ranking loss. The head is discarded after training.

| λ | Dense Val R@10 | Hybrid Val R@10 (best α) |
|---|---|---|
| 0 (ranking loss only) | **0.4525** | **0.5040** (α=0.4) |
| 0.2 | 0.4305 | 0.4805 (α=0.4) |
| 1.0 | 0.3440 | 0.4450 (α=0.5) |

The category loss lowered recall, so the final pipeline keeps λ = 0. To reproduce a row:
`python finetune.py --aspect_weight 0.2 --out outputs/bert_ft_mtl0.2 && python hybrid.py --model outputs/bert_ft_mtl0.2 --name hybrid_mtl0.2`.

Validation scores are from one run on an AWS SageMaker ml.g6.2xlarge (NVIDIA L4). On that GPU the hybrid step takes about 12 minutes, reranker training about 28 minutes, 4-epoch fine-tuning with hard negatives about 32 minutes (8 min/epoch vs 6 without), and reranking validation + test at depth 50 (about 1.1 million pairs) about 90 minutes per run. Each self-training round adds about 3.3 hours (bi-encoder about 41 minutes at 10 min/epoch, reranker about 36 minutes, reranking about 90 minutes). The 512-token cross-encoder takes about 46 minutes to train and about 100 minutes to rerank validation + test. The whole `run.sh` takes about 15 hours.
The DeBERTa-v3-base reranker needs more GPU memory than BERT (disentangled attention): without gradient checkpointing its training ran out of memory on the L4, so `run.sh` uses `--grad_ckpt` (training peak 5.7 GB) and `--infer_bs 64` (inference peak 7.5 GB). Its first run on the L4 reached validation 0.6855 (β = 0.8), but the AWS credit ran out before test inference finished. The submitted `rerank_st3_deb` predictions therefore come from a second run of the stages it depends on (`bert_ft` → `hybrid` → `bert_ft_st3` → `hybrid_st3` → DeBERTa, with the same code and `pseudo2.json`) on a rented NVIDIA RTX 4090 (torch 2.14.1, CUDA 13.2, transformers 4.41.0). That run scored hybrid 0.5100 / 0.5560 (L4: 0.5040 / 0.5630) and DeBERTa 0.6800, so GPU nondeterminism moves validation scores by up to about 0.7 points (about 14 queries). On the 4090, DeBERTa training took 1 h 17 min (0.8 s/step vs 2.6 on the L4) and reranking validation + test about 2.2 hours.

Ensemble weight sweep on validation (`ensemble.py`; w = 1 is DeBERTa alone, w = 0 is BERT-512 alone):

| w | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Recall@10 | 0.6610 | 0.6705 | 0.6735 | 0.6830 | 0.6830 | **0.6935** | 0.6880 | 0.6885 | 0.6865 | 0.6845 | 0.6800 |

Every weight from 0.3 to 0.9 beats both rerankers alone, so the two backbones make different mistakes. At w = 0.5, an item that only DeBERTa ranks r and a different item that only BERT ranks r get equal scores, and ties keep DeBERTa's order, so part of the peak may come from that tie-breaking. The two runs' hybrid candidates come from different GPUs (L4 and RTX 4090).

Training gold items (`ensemble.py --demote`). All 20,000 training queries have different gold items, so the dataset was built without reusing a product, and 45.6% of the hybrid top-50 slots of validation queries (42.9% of our test top-1 predictions) are training gold items. We asked on the LMS Q&A board whether training gold items may be removed from, or scored lower for, test queries. The TA answered: "It's up to you. However, training gold items can still be correct answers to test queries." This uses only `train_gold.json`, never test labels. Because such items can still be answers, we compare removal (λ = 0) with demotion (λ = 0.1, the item stays but rarely in the top 10) on Kaggle. On validation only the 18,000 training-split golds are demoted, and validation golds are never training golds, so validation overstates the gain. Two reranker runs give too few replacement candidates once those items are removed (λ = 0: 0.7260), so six runs are fused:

| Runs fused | λ = 1 | λ = 0.3 | λ = 0.1 | λ = 0 |
|---|---|---|---|---|
| DeBERTa + BERT-512 (0.5 / 0.5) | 0.6935 | – | 0.7250 | 0.7260 |
| six runs (0.3, 0.3, 0.1 × 4) | 0.6855 | 0.7190 | 0.7370 | 0.7480 |

On Kaggle the opposite happened: removal scored 0.4572 and demotion 0.6526, against 0.7356 for the best submission at that time. So many test queries do have a training gold item as their answer, as the TA warned. Our validation split cannot show this: validation queries are held-out training queries, and no two training queries share a gold item, so a validation gold is never a training gold. The final submission therefore keeps all items.
Training gold items can be correct answers to test queries, as the TA stated, so they stay in the candidate set.

Review-to-review matching (`review_match.py`, not in the final pipeline): BM25 between the query reviews and the reviews of each training instance. Validation cannot test it, so a proxy splits each validation instance into a 2-review document added to the index and a 3-review query: Recall@10 is only 0.1685 (Recall@1 0.051), it finds the gold in 6.4% of the queries the final fusion misses, and fusing it lowers the proxy score at every weight (0.6935 → 0.6865 at weight 0.1). Reviews of the same product share few words. Appending training reviews to the catalog documents of BM25 helps products that have reviews (proxy 0.336 → 0.369) but buries those that do not (0.1495), so neither is used.
Validation = 2,000 train instances held out with seed 42 (`common.load_data`); fine-tuning uses the other 18,000.

Pretrained model: [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased).
Its model card lists BookCorpus and English Wikipedia as the only pretraining data, so it was not trained on Amazon product data.
Final reranker backbones: [`microsoft/deberta-v3-base`](https://huggingface.co/microsoft/deberta-v3-base) and [`microsoft/deberta-v3-large`](https://huggingface.co/microsoft/deberta-v3-large), both pretrained with the same 160 GB corpus as RoBERTa (Wikipedia, BookCorpus, CC-News, Stories, OpenWebText; DeBERTaV3 paper, Section 4.1 and Appendix A.2). It was not fine-tuned on Amazon data, but the web-crawled parts of that corpus may contain some product pages.

No external LLM API is called.

## Data

Put the provided files in the repository root (or set `DATA_DIR=/path/to/data`):

```
catalog.json  train_gold.json  test_queries.json  category_taxonomy.txt
```

## Reproduce

```bash
bash run_all.sh    # the entire pipeline, from the provided data to the final 2021270653_final.csv
```

`run_all.sh` runs these five scripts in order (each needs the outputs of the ones before it):

```bash
bash run.sh        # 18k training split, validation held out
bash run_full.sh   # all 20,000 training instances (validation included), 512/256-token bi-encoder inputs
bash run_large.sh  # DeBERTa-v3-large reranker (18k split)
bash run_large_full.sh  # DeBERTa-v3-large reranker (all 20,000 instances) and the 6-run ensemble
bash run_prop.sh   # query-item graph feature propagation; writes the final 2021270653_final.csv
```

Training everything takes more than a day on one GPU, and a retrained model can differ slightly on another GPU. To rebuild exactly the submitted file without training, download the saved rankings, `intermediate.zip` (**download link: TODO, Google Drive**), and run:

```bash
pip install -r requirements.txt
unzip intermediate.zip   # in the repository root; fills outputs/ with the six reranker rankings and the propagated list
bash run_fuse.sh         # weighted RRF only (CPU, under a minute); writes the same 2021270653_final.csv
```

`run.sh` installs `requirements.txt`, runs every step, and copies the final predictions (`outputs/ensemble_deb_l512.csv`: round-2 self-trained bi-encoder → hybrid → round-2 self-trained DeBERTa-v3-base and BERT cross-encoders with 512 input tokens → weighted RRF of the two rankings) to `2021270653_final.csv`; `run_full.sh`, `run_large.sh` and `run_prop.sh` then replace it.
Per-method submissions go to `outputs/<name>.csv` and validation scores to `outputs/val_results.tsv`.
`bash run_full.sh` (after `run.sh`) retrains the pipeline on all 20,000 training instances (`FULL_TRAIN=1`, validation instances included) with 512/256-token bi-encoder inputs and the hyperparameters chosen on validation fixed (`hybrid.py --alpha`, `rerank.py --beta`), fuses its two rerankers with the two from `run.sh`, and copies the result (`outputs/ensemble4_full_18k.csv`) to `2021270653_final.csv`. Its validation scores are not held out.
`bash run_large.sh` (after both) builds the 512/256-token stage-1 candidates of the 18k split (`run_len.sh`) if missing, trains the DeBERTa-v3-large reranker on them, predicts test only if validation Recall@10 reaches 0.67, fuses it (weight 0.5) with the four base rerankers (0.125 each), and copies the result (`outputs/ensemble5_L05.csv`) to `2021270653_final.csv`. It took about 9.7 hours on an RTX 4090 (24 GB).
`bash run_large_full.sh` (after `run_large.sh`) retrains the DeBERTa-v3-large reranker on all 20,000 training instances with the 18k recipe fixed (lr 1e-5, β 0.9) and fuses both large rerankers (0.25 each) with the four base rerankers (0.125 each) into `outputs/ensemble6.csv`. It took about 9.5 hours on an RTX 4090 (24 GB); its validation scores are not held out.
`bash run_prop.sh` (last) embeds items and queries with the 512/256 bi-encoder (`category.py --embed_only`, cached in `outputs/category_emb.pt`), propagates the embeddings of all 20,000 training queries to their items, fuses the resulting list into `ensemble6` (or `ensemble5_L05` if `run_large_full.sh` was not run; λ 2, w 0.5), and copies it to `2021270653_final.csv`, the final submission. It needs no training and takes a few minutes.
Random seeds are fixed to 42 for Python, NumPy, and PyTorch.

### AWS SageMaker (NVIDIA L4)

1. Clone this repository under `/home/ec2-user/SageMaker/`. Only that folder persists after the instance stops.
2. Upload the data files into the repository folder.
3. Open a notebook with the `conda_pytorch` kernel and run:

   ```python
   import sys
   !PYTHON={sys.executable} bash run_all.sh
   ```

   Run it from a notebook cell, not a terminal. The instance auto-stops after 60 minutes without a running cell.
4. Stop the instance when it finishes.

## Files

- `common.py`: seeds, data loading, text cleaning, Recall@10, submission writer
- `bm25.py`: sparse-matrix BM25 retrieval
- `dense.py`: bi-encoder encoding and retrieval (zero-shot or fine-tuned checkpoint)
- `finetune.py`: contrastive fine-tuning of the bi-encoder (optional hard negatives, aspect head, pseudo-labelled test queries)
- `hybrid.py`: weighted reciprocal rank fusion of BM25 and the fine-tuned bi-encoder; saves the fused top-50 candidates
- `rerank.py`: cross-encoder reranker trained on the hybrid candidates (optional pseudo-labelled test queries)
- `ensemble.py`: weighted RRF of finished runs, optionally demoting training gold items (reads `outputs/<name>_val.npz` or `<name>_cands.npz`, and `outputs/<name>.csv`)
- `pseudo.py`: confidence-filtered, weighted pseudo labels for test queries (self-training)
- `category.py`: assignment P5b category classifiers (inner product / label GCN) for reranking (not adopted); `--embed_only` writes the bi-encoder embeddings used by `propagate.py`
- `propagate.py`: feature propagation over the query–item graph (training queries → their items), retrieval with the propagated item embeddings, RRF into a finished run
- `case_study.py`: validation error analysis for the report (reads `outputs/<name>_val.npz` from `rerank.py`; writes `outputs/case_study.md`)
- `run_all.sh`: entire pipeline (calls the five `run*.sh` scripts listed under Reproduce)
- `run_fuse.sh`: final fusion from the saved rankings in `intermediate.zip`
- `run.sh`: 18k-split pipeline
