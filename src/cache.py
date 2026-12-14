"""The cache of answers in Redis. The same question, asked again, costs nothing.

The key holds everything the answer depends on: the normalised question, the model, the prompts and tool
descriptions, the code, the corpus and the settings, the access groups of the user and the user's memory. A change of
any of them is a miss, so nothing has to be cleared by hand.
"""

import hashlib
import json
from functools import lru_cache

from llm import ROOT

# the answer depends on every file of these folders: a new prompt, a new corpus or new code must not get old answers
VERSIONED = ("src", "prompts", "data")


@lru_cache(maxsize=None)
def files_version() -> str:
    """One hash of the code, the prompts, the corpus and config.toml, computed once per process."""
    digest = hashlib.sha256()
    paths = [ROOT / "config.toml"]
    for folder in VERSIONED:
        paths += sorted(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def key_of(agent, user: str, question: str) -> str:
    parts = {
        "question": " ".join(question.split()).casefold(),
        "model": getattr(agent.llm.config, "model", None),
        "prompts": agent.info.get("prompts"),
        "texts": [agent.system, agent.partial_prompt, agent.critic_prompt, agent.specs],
        "files": files_version(),
        "groups": sorted(agent.groups_for(user)),
        "memory": agent.memory.note(user) if agent.memory else None,
    }
    return "answer:" + hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cacheable(trace: dict) -> bool:
    """Only a complete, clean answer is kept. Not an error, not a partial answer, not a turn with a failed or refused
    tool call (the source may work next time), not a proposed action (it belongs to one user and one request), not a
    question with personal data (two people with different numbers would look the same after masking)."""
    calls = [call for step in trace["steps"] for call in step["tool_calls"]]
    return (trace["stop"] == "answer" and not trace["partial"] and bool(trace["answer"])
            and not trace.get("pending_action")
            and not trace.get("pii")
            and not trace.get("fallback")       # the key names the main model: do not serve the spare one's answer
            and all(call["status"] == "ok" for call in calls)
            and not trace.get("critic", {}).get("skipped"))       # a rule of the critic was left unchecked


async def get(redis, key: str) -> dict | None:
    raw = await redis.get(key)
    return json.loads(raw) if raw else None


async def put(redis, key: str, value: dict, ttl: int) -> None:
    await redis.set(key, json.dumps(value, ensure_ascii=False), ex=ttl)
