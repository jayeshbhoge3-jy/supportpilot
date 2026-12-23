# E3/E4: Prompt/Tier Routing & FAQ Response Cache Ablation

- Repeated policy benchmark: `20` total turns (10 unique FAQs x 2 passes, `LLM_MODE=fake`)

| Variant | Total Elapsed (ms) | LLM Calls | Cache Hits | Cache Misses |
| --- | ---: | ---: | ---: | ---: |
| Without FAQ Cache | 2857.86 | 40 | 0 | 0 |
| With FAQ Cache (`cache_ttl_faq_s=3600`) | 711.94 | 30 | 10 | 10 |
