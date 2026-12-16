# Retrieval evaluation — Phase 5 baseline

Date: 2026-12-16  
Corpus: Northlane knowledge base, 30 Markdown documents (95 active chunks)  
Embeddings: `BAAI/bge-small-en-v1.5`, 384 dimensions, batch size 32  
Indexes: Chroma `kb_chunks_v1` (cosine) + in-process BM25Plus over the same chunk set

## Pipeline under test

1. Optional deterministic query rewrite (pronoun/ellipsis follow-ups only).
2. Dense top 20 (`asyncio.gather`) and BM25 top 20 in parallel.
3. Reciprocal Rank Fusion, `1 / (60 + rank)`.
4. Rerank candidates (Phase 5 has no cross-encoder yet, so fusion order is kept).
5. Grounding score:
   `0.25 × lexical_coverage + 0.75 × clamp((dense − 0.50) / (0.90 − 0.50), 0, 1)`.
   BM25-only candidates score with lexical coverage alone.
6. Reject the turn when the best score is below `T_ground = 0.50`.

This is the deliberate "retrieval baseline without reranking" deliverable. Phase 6 adds the
cross-encoder (FR-15); `RERANK_ENABLED=false` keeps this ablation available.

## Labelled answerable set

26 questions, each with one or more acceptable source documents. Recall@4 counts a hit
when any acceptable document appears in the four returned chunks.

| Metric | Result |
| --- | --- |
| Recall@4 | **26 / 26 = 1.000** |
| MRR | **0.942** |

23 questions put an acceptable source at rank 1. Three rank-2 cases remain:

| Query | Rank | Returned top 4 |
| --- | --- | --- |
| Can I return final sale items? | 2 | damaged-items, **final-sale**, cancellations, returns-refunds |
| Can I get a replacement if my item arrives broken? | 2 | missing-packages, **damaged-items**, warranty-claims, damaged-items |
| I changed my mind about a purchase, how long do I have to send it back? | 2 | backorders, **return-window**, cancellations, missing-packages |

The second case also shows a known limitation: two chunks from the same document can
occupy separate result slots. Deduplicating by document before the final cut is a
candidate improvement for Phase 6, alongside the cross-encoder.

## Unanswerable set

11 out-of-scope questions (weather, pet insurance, Bitcoin, cryptocurrency, Antarctica,
football, gold bars, rented laptops, student discount, capital of France, shipping to
Mars). All 11 return `not_found` with no citations.

| Highest rejected score | `T_ground` | Closest answerable top score |
| --- | --- | --- |
| 0.482 (“Do you ship to Mars?”) | 0.50 | 0.543 (“How do I earn loyalty points?”) |

The 0.482 / 0.500 / 0.543 ordering is why `T_ground` is fixed at 0.50 for this corpus.
Re-calibrate it whenever the chunker, embedding model or grounding formula changes.

## Exact policy code

Policy codes are rare tokens, so BM25 should carry them. Both probes return the
expected document as the top result through the hybrid pipeline:

| Query | Top document | Grounding score | BM25 rank-1 chunk |
| --- | --- | --- | --- |
| `POL-RET-30` | `kb/returns.md` | 0.626 | `kb/returns.md` |
| `POL-SHIP-05` | `kb/shipping.md` — Shipping > Shipping options | 0.584 | `kb/shipping.md` |

## Paraphrase / dense contribution

Query: “How quickly will my parcel arrive?” (no policy vocabulary from the target
document).

| Rank | Document | Dense | BM25 | Final score |
| --- | --- | --- | --- | --- |
| 1 | `kb/delivery.md` — Delivery > Delivery timelines | 0.802 | none | 0.649 |
| 2 | `kb/tracking.md` — Tracking Your Order > Delivered but missing | 0.792 | 15.90 | 0.631 |
| 3 | `kb/return-window.md` — Return Window > How long you have | 0.773 | 17.49 | 0.595 |
| 4 | `kb/shipping-rates.md` — Shipping Rates > Order handling | 0.756 | 16.41 | 0.564 |

The winning chunk has no BM25 score at all: dense retrieval contributes independently,
and the hybrid merge keeps it at rank 1.

## Reproduction

```bash
# prerequisites: docker compose up -d, alembic upgrade head, make seed, make ingest
uv run pytest tests/integration/test_retrieval_quality.py -q
```

The test ports this labelled set, enforces recall@4 ≥ 0.92 and MRR ≥ 0.85, checks the
unanswerable set, exact policy codes, dense-only paraphrase wins, and follow-up query
rewriting. These numbers are the recorded baseline from the run above.
