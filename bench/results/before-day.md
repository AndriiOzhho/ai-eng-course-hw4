# Benchmark: before-day

2026-12-15T09:43:58+00:00, openai/gpt-4o-mini, 72 requests (24 queries x 3 runs).

Start of the process: search models and index 3.2 s. First request after it (cold): TTFT 5.87 s, total 6.65 s.

| seconds | p50 | p99 | mean |
| --- | --- | --- | --- |
| TTFT | 3.84 | 18.4 | 4.74 |
| end to end | 5.22 | 18.4 | 5.81 |
| stage: model | 3.99 | 11.5 | 4.43 |
| stage: retrieval | 0.03 | 0.2 | 0.04 |
| stage: rerank | 1.21 | 6.93 | 1.33 |
| stage: tools | 0.0 | 0.02 | 0.0 |
| stage: guardrails | 0.0 | 0.01 | 0.0 |

| TTFT by path | requests | p50 | p99 |
| --- | --- | --- | --- |
| streamed as written | 57 | 3.74 | 7.22 |
| checked first, or no text to stream | 15 | 6.82 | 18.4 |

| per request | value |
| --- | --- |
| model calls | 2.43 |
| input tokens (of them cached) | 7229 (6146) |
| output tokens | 172 |
| **USD per 1000 requests, charged by the provider** | **0.727** |
| USD per 1000 requests, by the price list | 1.188 |
| answered by the spare model | 0 |
| not finished normally | 0 |
