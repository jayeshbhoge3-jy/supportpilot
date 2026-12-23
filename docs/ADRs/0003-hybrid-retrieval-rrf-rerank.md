# ADR 0003: Hybrid Retrieval (Dense + BM25 + RRF + Cross-Encoder)

- Status: accepted
- Date: 2026-12-14

## Context

Pure semantic search struggles on exact order codes and policy identifiers; pure keyword BM25 misses paraphrases and synonyms.

## Decision

Execute ChromaDB cosine vector search (`top 20`) and in-process BM25 (`top 20`) in parallel via `asyncio.gather`, merge candidates with Reciprocal Rank Fusion (`k = 60`), apply an optional local FastEmbed cross-encoder reranker (`RERANK_ENABLED=true`), and gate final chunks on `T_ground`.

## Consequences

- `DbKbStore` remains the system of record for chunk text and versions.
- If ChromaDB or the embedder fails, the pipeline degrades to BM25-only and flags `degraded=true` in traces rather than failing the turn.
