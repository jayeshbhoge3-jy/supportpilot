# E2: Retrieval Mode Ablation (Offline Corpus)

| Mode | Queries | Recall@4 | MRR | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| dense_only | 20 | 0.8000 | 0.7250 | 4.36 |
| bm25_only | 20 | 1.0000 | 1.0000 | 2.21 |
| hybrid_rrf | 20 | 0.9000 | 0.8500 | 5.52 |

> Note: Measured in-process against the 30 KB markdown corpus using deterministic lexical/BM25 indexes (`LLM_MODE=fake`).
