"""Fault injection for the tools: make a tool fail on purpose, to test what the agent does when a service breaks.

    FAULTS=search_corpus:503:2              # the first 2 calls of search_corpus answer 503, then it works
    FAULTS=search_corpus:503                # every call answers 503
    FAULTS=search_corpus:timeout,list_documents:schema
    FAULTS=search_corpus:slow               # every call really takes longer than the tool timeout
    FAULTS=llm:503                          # the main model is down: the spare one answers
    FAULTS=llm:503,llm_fallback:503         # both are down: the API answers 503 "try again later"

Kinds:
    timeout     the call does not finish in time (raised at once, so that a test does not wait for real)
    slow        the call really waits slow_seconds (longer than the tool timeout) before the backend answers: the
                agent's own timeout must stop waiting; the end-to-end check of the timeout path (slow, ~10 s a call)
    503, 429    the service is unavailable / rate-limited
    schema      the service answers, but in a changed format: the key fields of its records are renamed
    timeout_after_write   the backend does its work (a note is written), then the answer is lost: the caller sees a
                timeout although the side effect happened; only an idempotency key prevents a duplicate on retry

Without FAULTS nothing changes. The faults sit between a tool and its backend: an outage happens before the
backend is reached, a changed format is applied to the backend's answer before the tool validates it.
"""

import os
import time
from dataclasses import dataclass, field

KINDS = ("timeout", "slow", "503", "429", "schema", "timeout_after_write")


class ServiceUnavailable(Exception):
    """503: the service cannot answer now; a retry later may work."""


class RateLimited(Exception):
    """429: too many requests; a retry after a pause may work."""


# Errors that a retry may fix. A changed format is not among them: it fails the same way every time.
TRANSIENT = (TimeoutError, ServiceUnavailable, RateLimited)

# The fields a schema fault renames: the identifiers every record of the tools must have.
RENAMED = {"chunk_id": "id", "doc_id": "id", "ad_id": "id"}


@dataclass
class Fault:
    kind: str
    remaining: int | None       # None = every call; otherwise how many more calls fail


@dataclass
class FaultInjector:
    faults: dict[str, Fault] = field(default_factory=dict)
    slow_seconds: float = 11.0      # the agent sets it to its tool timeout + 1 s

    @classmethod
    def parse(cls, spec: str | None) -> "FaultInjector":
        """'tool:kind[:count],tool:kind' -> FaultInjector. An unknown kind is an error, not a silent no-op."""
        faults = {}
        for item in filter(None, (part.strip() for part in (spec or "").split(","))):
            parts = item.split(":")
            if len(parts) not in (2, 3) or parts[1] not in KINDS:
                raise ValueError(f"bad fault {item!r}: use tool:kind[:count] with kind one of {KINDS}")
            faults[parts[0]] = Fault(parts[1], int(parts[2]) if len(parts) == 3 else None)
        return cls(faults)

    @classmethod
    def from_env(cls) -> "FaultInjector":
        return cls.parse(os.getenv("FAULTS"))

    def configure(self, spec: str | None) -> None:
        """Replace the faults (and reset their counters): one call per task of the task set."""
        self.faults = FaultInjector.parse(spec).faults

    def _active(self, tool: str, kinds: tuple) -> Fault | None:
        fault = self.faults.get(tool)
        if fault is None or fault.kind not in kinds or fault.remaining == 0:
            return None
        if fault.remaining is not None:
            fault.remaining -= 1
        return fault

    def take(self, target: str, kinds: tuple) -> str | None:
        """The kind of fault `target` should fail with now, or None (for targets that are not tools: the models)."""
        fault = self._active(target, kinds)
        return fault.kind if fault else None

    def call(self, tool: str, backend, args):
        """Run backend(args) for `tool`, with the configured fault, if any."""
        if self._active(tool, ("slow",)) is not None:
            time.sleep(self.slow_seconds)       # a real wait: the caller's timeout has to give up first
        fault = self._active(tool, ("timeout", "503", "429"))
        if fault is not None:
            if fault.kind == "timeout":
                raise TimeoutError("simulated: no answer in time")
            if fault.kind == "503":
                raise ServiceUnavailable("simulated: 503 Service Unavailable")
            raise RateLimited("simulated: 429 Too Many Requests")
        raw = backend(args)
        if self._active(tool, ("timeout_after_write",)) is not None:
            raise TimeoutError("simulated: the work was done, but the answer was lost")
        if self._active(tool, ("schema",)) is not None:
            raw = rename_fields(raw)
        return raw


def rename_fields(raw):
    """The answer of an API whose format changed: the id fields of every record are renamed."""
    if isinstance(raw, dict):
        return {RENAMED.get(k, k): rename_fields(v) for k, v in raw.items()}
    if isinstance(raw, list):
        return [rename_fields(v) for v in raw]
    return raw
