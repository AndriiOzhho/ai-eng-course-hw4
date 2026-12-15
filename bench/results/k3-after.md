# Benchmark: after

2026-12-15T07:46:39+00:00, openai/gpt-4o-mini, 72 requests (24 queries x 3 runs).

Start of the process: search models and index 3.3 s. First request after it (cold): TTFT 5.28 s, total 6.23 s.

| seconds | p50 | p99 | mean |
| --- | --- | --- | --- |
| TTFT | 3.39 | 14.88 | 4.07 |
| end to end | 4.67 | 14.88 | 5.14 |
| stage: model | 3.63 | 8.42 | 3.87 |
| stage: retrieval | 0.03 | 0.2 | 0.03 |
| stage: rerank | 1.17 | 6.33 | 1.23 |
| stage: tools | 0 | 0.02 | 0.0 |
| stage: guardrails | 0.0 | 0.01 | 0.0 |

| TTFT by path | requests | p50 | p99 |
| --- | --- | --- | --- |
| streamed as written | 59 | 3.2 | 8.49 |
| checked first, or no text to stream | 13 | 6.3 | 14.88 |

| per request | value |
| --- | --- |
| model calls | 2.39 |
| input tokens (of them cached) | 6865 (5947) |
| output tokens | 174 |
| **USD per 1000 requests, charged by the provider** | **0.688** |
| USD per 1000 requests, by the price list | 1.134 |
| answered by the spare model | 0 |
| not finished normally | 0 |
