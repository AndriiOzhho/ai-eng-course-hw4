# Benchmark: before

2026-12-15T00:32:20+00:00, openai/gpt-4o-mini, 72 requests (24 queries x 3 runs).

Start of the process: search models and index 2.8 s. First request after it (cold): TTFT 3.87 s, total 4.74 s.

| seconds | p50 | p99 | mean |
| --- | --- | --- | --- |
| TTFT | 3.16 | 15.07 | 4.12 |
| end to end | 4.51 | 15.07 | 5.06 |
| stage: model | 3.33 | 9.92 | 3.7 |
| stage: retrieval | 0.03 | 0.17 | 0.04 |
| stage: rerank | 1.14 | 6.24 | 1.32 |
| stage: tools | 0 | 0.02 | 0.0 |
| stage: guardrails | 0.0 | 0.01 | 0.0 |

| TTFT by path | requests | p50 | p99 |
| --- | --- | --- | --- |
| streamed as written | 57 | 3.09 | 7.56 |
| checked first, or no text to stream | 15 | 5.95 | 15.07 |

| per request | value |
| --- | --- |
| model calls | 2.39 |
| input tokens (of them cached) | 6979 (6075) |
| output tokens | 170 |
| **USD per 1000 requests, charged by the provider** | **0.694** |
| USD per 1000 requests, by the price list | 1.149 |
| answered by the spare model | 0 |
| not finished normally | 0 |
