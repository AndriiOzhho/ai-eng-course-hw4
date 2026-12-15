# Benchmark: after

2026-12-15T08:09:20+00:00, openai/gpt-4o-mini, 72 requests (24 queries x 3 runs).

Start of the process: search models and index 3.1 s. First request after it (cold): TTFT 4.76 s, total 5.57 s.

| seconds | p50 | p99 | mean |
| --- | --- | --- | --- |
| TTFT | 3.62 | 16.31 | 4.64 |
| end to end | 5.18 | 16.31 | 5.78 |
| stage: model | 4.08 | 9.77 | 4.42 |
| stage: retrieval | 0.03 | 0.18 | 0.04 |
| stage: rerank | 1.17 | 6.36 | 1.32 |
| stage: tools | 0.0 | 0.01 | 0.0 |
| stage: guardrails | 0.0 | 0.01 | 0.0 |

| TTFT by path | requests | p50 | p99 |
| --- | --- | --- | --- |
| streamed as written | 57 | 3.51 | 8.57 |
| checked first, or no text to stream | 15 | 6.81 | 16.31 |

| per request | value |
| --- | --- |
| model calls | 2.43 |
| input tokens (of them cached) | 7311 (6416) |
| output tokens | 178 |
| **USD per 1000 requests, charged by the provider** | **0.722** |
| USD per 1000 requests, by the price list | 1.204 |
| answered by the spare model | 0 |
| not finished normally | 0 |
