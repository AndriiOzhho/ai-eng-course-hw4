"""Numbers about the running service, in the text format of Prometheus (GET /metrics). Four signals:

- latency:    agent_request_seconds (per endpoint), agent_stage_seconds (model, retrieval, rerank, tools)
- traffic:    agent_requests_total, agent_cache_total, agent_tokens_total, agent_cost_usd_total
- errors:     agent_requests_total by status, agent_llm_failures_total (429 of the provider, 5xx, timeouts),
              agent_tool_errors_total, agent_guardrail_blocks_total, agent_unknown_answers_total ("I don't know")
- saturation: agent_requests_in_progress, agent_refused_total (rate limit, budget), agent_budget_used_ratio,
              agent_jobs_unfinished
"""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from evals import NOT_FOUND, norm

SECONDS = (0.05, 0.25, 0.5, 1, 2, 4, 6, 8, 12, 20, 30, 60, 120)


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()     # its own registry: nothing global, a test starts from zero

        def counter(name, text, labels=()):
            return Counter(name, text, labels, registry=self.registry)

        def histogram(name, text, labels=()):
            return Histogram(name, text, labels, registry=self.registry, buckets=SECONDS)

        def gauge(name, text, labels=()):
            return Gauge(name, text, labels, registry=self.registry)

        self.requests = counter("agent_requests", "HTTP requests", ["endpoint", "status"])
        self.request_seconds = histogram("agent_request_seconds", "Time to the end of the response", ["endpoint"])
        self.stage_seconds = histogram("agent_stage_seconds", "Time of one turn spent in a stage", ["stage"])
        self.in_progress = gauge("agent_requests_in_progress", "Requests being served now")
        self.turns = counter("agent_turns", "Turns of the agent", ["stop"])
        self.unknown = counter("agent_unknown_answers", "Answers that say the documents do not have it")
        self.tool_errors = counter("agent_tool_errors", "Tool calls that did not succeed", ["kind"])
        self.llm_calls = counter("agent_llm_calls", "Attempts to call the model")
        self.llm_failures = counter("agent_llm_failures", "Attempts that failed", ["kind"])
        self.guardrail_blocks = counter("agent_guardrail_blocks", "What a guardrail stopped or removed", ["rule"])
        self.pii = counter("agent_pii_masked", "Questions in which personal data was masked", ["kind"])
        self.refused = counter("agent_refused", "Requests refused by a limit", ["reason"])
        self.cache = counter("agent_cache", "Questions looked up in the cache", ["result"])
        self.tokens = counter("agent_tokens", "Tokens of the model", ["direction"])
        self.cost = counter("agent_cost_usd", "Money spent on the model, USD")
        self.budget_used = gauge("agent_budget_used_ratio", "Share of today's budget used", ["user"])
        self.jobs_unfinished = gauge("agent_jobs_unfinished", "Background jobs queued or running")
        self.fallbacks = counter("agent_fallback_turns", "Turns in which the spare model answered")

    def model_call(self, failure: str | None) -> None:
        """One attempt to call the model; `failure` is its kind, None for a reply."""
        self.llm_calls.inc()
        if failure:
            self.llm_failures.labels(failure).inc()

    def turn(self, trace: dict) -> None:
        self.turns.labels(trace["stop"].split(":")[0]).inc()
        if trace.get("fallback"):
            self.fallbacks.inc()
        for event in trace.get("guardrails", []):
            self.guardrail_blocks.labels(f"{event['rail']}:{event['rule']}").inc()
        for kind in trace.get("pii", []):
            self.pii.labels(kind).inc()
        for stage, seconds in trace["stages"].items():
            self.stage_seconds.labels(stage).observe(seconds)
        self.tokens.labels("in").inc(trace["tokens_in"])
        self.tokens.labels("out").inc(trace["tokens_out"])
        self.cost.inc(trace["usd"])
        for call in (c for step in trace["steps"] for c in step["tool_calls"]):
            if call["status"] in ("error", "skipped"):
                self.tool_errors.labels(call["error_kind"] or "failed").inc()
        if any(phrase in norm(trace["answer"] or "") for phrase in NOT_FOUND):
            self.unknown.inc()

    def exposition(self) -> bytes:
        return generate_latest(self.registry)
