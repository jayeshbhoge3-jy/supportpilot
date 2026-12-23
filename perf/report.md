# SupportPilot Performance Benchmark Report

- Generated: `2026-12-23T09:16:25.157310+00:00`
- Mode: `in_process_testclient_fake_llm` (`ENV=ci`, `LLM_MODE=fake`, `CHECKPOINTER=memory`, in-memory metrics/cache stubs)
- Iterations per endpoint: `50`

| Endpoint / Flow | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |
| --- | ---: | ---: | ---: | ---: |
| `GET /healthz` | 4.42 | 5.03 | 8.76 | 4.47 |
| `GET /metrics` | 5.1 | 6.57 | 168.4 | 9.09 |

> Note: Full multi-container Locust runs against PostgreSQL + Redis + ChromaDB + live SSE turn streaming are executed via `locust -f perf/locustfile.py --host http://localhost:8000`.
