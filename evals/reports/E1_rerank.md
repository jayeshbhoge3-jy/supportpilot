# E1 — Reranking ablation (Phase 6)

Generated: 2026-12-17T15:41:18+00:00  
Corpus: 30 documents, 95 active chunks  
Models: `BAAI/bge-small-en-v1.5` embeddings, `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder  
Dataset: 26 labelled answerable questions, 11 unanswerable questions

## Toggle under test

Only `Settings.rerank_enabled` changes between runs; the embedder, Chroma
collection, BM25 index, RRF settings and the reranker instance are shared.

- `rerank_off`: `RERANK_ENABLED=false`, baseline grounding score with `T_ground=0.5`.
- `rerank_on`: `RERANK_ENABLED=true`, cross-encoder rescoring of up to `rerank_n=20` candidates with `T_ground_rerank=-6.5`.

## Results

| Metric | Rerank off | Rerank on | Delta (on − off) |
| --- | ---: | ---: | ---: |
| Recall@4 (26/26 → 26/26) | 1.000 | 1.000 | +0.000 |
| MRR | 0.942 | 0.962 | +0.019 |
| Context precision@4 (offline proxy) | 0.577 | 0.635 | +0.058 |
| Answerable false not-found | 0 | 0 | +0 |
| Unanswerable rejection rate (11/11 → 11/11) | 1.000 | 1.000 | +0.000 |
| Search latency mean (ms) | 79.5 | 231.1 | +151.7 |
| Search latency p95 (ms) | 87.3 | 268.3 | +180.9 |
| Rerank stage mean (ms) | n/a | 147.5 | +147.5 |

Reranked queries in `rerank_on`: 26/26 (off: 0/26).  
Grounding margin: answerable min top score 0.543 (off) / -5.699 (on); unanswerable max best score 0.482 (off) / -7.132 (on).

## Rank changes on the labelled set

| Query | Rank off | Rank on | Top-4 off | Top-4 on |
| --- | ---: | ---: | --- | --- |
| How long does express shipping take? | 1 | 2 | kb/shipping-rates.md, kb/backorders.md, kb/delivery.md, kb/tracking.md | kb/backorders.md, kb/delivery.md, kb/shipping-rates.md, kb/shipping.md |
| Can I get a replacement if my item arrives broken? | 2 | 1 | kb/missing-packages.md, kb/damaged-items.md, kb/warranty-claims.md, kb/damaged-items.md | kb/damaged-items.md, kb/damaged-items.md, kb/missing-packages.md, kb/final-sale.md |
| I changed my mind about a purchase, how long do I have to send it back? | 2 | 1 | kb/backorders.md, kb/return-window.md, kb/cancellations.md, kb/missing-packages.md | kb/return-window.md, kb/cancellations.md, kb/backorders.md, kb/delivery.md |

## Notes on method

- Offline retrieval metrics only. Faithfulness and LLM-judged context precision/recall use RAGAS in Phase 9 on the full golden set; Phase 6 records the E1 retrieval and latency effect on the small labelled set.
- `context_precision_at_4` is the offline proxy `acceptable returned / returned`; `context_recall_at_4` equals Recall@4 on this set.
- Latency is end-to-end `HybridRetrievalService.search` wall time per question (dense + BM25 + fusion + optional rerank), after one warm-up query per mode.
- Both modes share one `FastEmbedReranker` instance; with `RERANK_ENABLED=false` the retrieval service never calls it.

## Reproduction

```bash
make eval-ablation
# or: uv run python -m evals.rerank_ablation
```

Prerequisites: `docker compose up -d`, `make migrate`, `make seed`, `make ingest`.
