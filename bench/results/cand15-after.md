# Benchmark: after

2026-12-15T09:25:12+00:00, openai/gpt-4o-mini, 72 requests (24 queries x 3 runs).

Start of the process: search models and index 3.8 s. First request after it (cold): TTFT 5.28 s, total 6.33 s.

| seconds | p50 | p99 | mean |
| --- | --- | --- | --- |
| TTFT | 3.92 | 19.22 | 5.02 |
| end to end | 5.46 | 19.22 | 6.1 |
| stage: model | 4.23 | 10.85 | 4.72 |
| stage: retrieval | 0.03 | 0.27 | 0.05 |
| stage: rerank | 1.04 | 8.06 | 1.32 |
| stage: tools | 0.0 | 0.03 | 0.0 |
| stage: guardrails | 0.0 | 0.01 | 0.0 |

| TTFT by path | requests | p50 | p99 |
| --- | --- | --- | --- |
| streamed as written | 57 | 3.75 | 10.1 |
| checked first, or no text to stream | 15 | 7.58 | 19.22 |

| per request | value |
| --- | --- |
| model calls | 2.49 |
| input tokens (of them cached) | 7649 (6530) |
| output tokens | 174 |
| **USD per 1000 requests, charged by the provider** | **0.762** |
| USD per 1000 requests, by the price list | 1.252 |
| answered by the spare model | 0 |
| not finished normally | 0 |
