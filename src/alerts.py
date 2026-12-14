"""One alert that asks for an action: the model of the agent keeps failing.

Condition: at least `min_calls` attempts to call the model in the last `window_s` seconds and at least `ratio` of
them failed. It goes to the owner of the service: a line "ALERT" in the log of the server and a record in
output/alerts.jsonl. It fires once and says "resolved" once; a single failed call that a retry repaired stays quiet.
"""

import json
import logging
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("uvicorn.error")

ACTION = ("Check the status page of the model provider and the balance and key of the account; if the outage "
          "goes on, switch [llm] in config.toml to another model and restart.")


class ModelFailureAlert:
    def __init__(self, path: Path, window_s: float = 300, min_calls: int = 5, ratio: float = 0.2,
                 clock=time.monotonic):
        self.path = path
        self.window_s = window_s
        self.min_calls = min_calls
        self.ratio = ratio
        self.clock = clock                  # a test moves the time itself
        self.firing = False
        self._calls: deque[tuple[float, bool]] = deque()

    def record(self, ok: bool) -> str | None:
        """One attempt to call the model. Returns "firing" or "resolved" when the state of the alert changes."""
        now = self.clock()
        self._calls.append((now, ok))
        while self._calls[0][0] < now - self.window_s:
            self._calls.popleft()
        failed = sum(1 for _, succeeded in self._calls if not succeeded)
        bad = len(self._calls) >= self.min_calls and failed / len(self._calls) >= self.ratio
        if bad == self.firing:
            return None
        self.firing = bad
        state = "firing" if bad else "resolved"
        record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "alert": "model_failures",
                  "state": state, "failed": failed, "calls": len(self._calls), "window_s": self.window_s,
                  "to": "the owner of the service", "action": ACTION if bad else "none"}
        log.log(logging.ERROR if bad else logging.INFO, "ALERT %s", json.dumps(record))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return state
