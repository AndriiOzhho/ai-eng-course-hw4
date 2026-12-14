"""Long-term memory: a few facts about a user that the agent keeps between sessions.

    store = MemoryStore(ROOT / "output" / "memory", ttl_days=180)
    store.remember("anna", "language", "en")     # one fact; a new value replaces the old one
    store.note("anna")                           # the text the agent puts before the conversation
    store.forget("anna", "language")             # or store.forget("anna") for everything
    store.feedback("anna", "down", "End every answer with a line 'Sources:'")   # a rule for the next answers

What is kept: only the keys of MEMORY_KEYS (answer language, answer length, research focus), each with the time of
its last change. No names, no other personal data, and never the access groups: those come from the host's
configuration. One JSON file per user.

How the stale is removed: a new value of a key replaces the old one; the user can forget one key or everything;
a fact older than ttl_days is not used and is dropped at the next write.

User feedback: /up only counts; /down with a comment keeps the comment as a rule for the next answers (at most
MAX_RULES, the oldest goes first; same ttl_days; /forget feedback). Only the comment is kept, never the question or
the answer it was about. A rule is about the form of answers: it never changes access rights or the safety rules.

The model writes a fact only through the tool remember, which waits for the user's confirmation like save_note:
a document cannot plant a fact, and the user sees what will be kept.
"""

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pii import mask

TIME = "%Y-%m-%d %H:%M:%S"
MAX_RULES = 5
MAX_RULE_CHARS = 200

# key -> (allowed values or None for free text, how the agent should read it)
MEMORY_KEYS = {
    "language": (("en", "uk"), "answer in this language, whatever the language of the question (en = English, "
                               "uk = Ukrainian)"),
    "answer_length": (("short", "detailed"), "the length of answers the user prefers"),
    "focus": (None, "the topic of the user's research: take it into account when you search and answer"),
}


def language_of(text: str) -> str:
    """'uk' if most letters are Cyrillic, otherwise 'en' (ids and quotes of English sources stay in Latin)."""
    letters = re.findall(r"[^\W\d_]", re.sub(r"\[[^\]]*\]", "", text))
    cyrillic = sum(1 for c in letters if "\u0400" <= c <= "\u04FF")
    return "uk" if letters and cyrillic / len(letters) > 0.5 else "en"


class RememberArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: Literal["language", "answer_length", "focus"]
    value: str = Field(min_length=2, max_length=80)

    @model_validator(mode="after")
    def allowed_value(self):
        allowed = MEMORY_KEYS[self.key][0]
        self.value = re.sub(r"\s+", " ", self.value).strip()
        if allowed and self.value.lower() not in allowed:
            raise ValueError(f"{self.key} must be one of {', '.join(allowed)}")
        if allowed:
            self.value = self.value.lower()
        return self


class MemoryStore:
    def __init__(self, folder: Path, ttl_days: int = 180):
        self.folder = Path(folder)
        self.ttl = timedelta(days=ttl_days)

    def path(self, user: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", user) or "user"
        return self.folder / f"{safe}.json"

    def _doc(self, user: str) -> dict:
        """The whole file of a user: facts, feedback rules, counts of ratings."""
        path = self.path(user)
        doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return {"user": user, "facts": doc.get("facts", {}), "feedback": doc.get("feedback", []),
                "ratings": doc.get("ratings", {"up": 0, "down": 0})}

    def _load(self, user: str) -> dict:
        return self._doc(user)["facts"]

    def _young(self, stamp: str, now: datetime) -> bool:
        return now - datetime.strptime(stamp, TIME) <= self.ttl

    def _fresh(self, facts: dict, now: datetime) -> dict:
        return {k: f for k, f in facts.items() if k in MEMORY_KEYS and self._young(f["updated"], now)}

    def _write(self, doc: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path(doc["user"]).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def _save(self, user: str, facts: dict) -> None:
        doc = self._doc(user)
        doc["facts"] = facts
        self._write(doc)

    def facts(self, user: str, now: datetime | None = None) -> dict[str, str]:
        """key -> value of the facts that are not stale."""
        return {k: f["value"] for k, f in self._fresh(self._load(user), now or datetime.now()).items()}

    def remember(self, user: str, key: str, value: str, now: datetime | None = None) -> dict:
        """Keep one fact. Returns {"status": "saved" | "already_saved", "previous": old value or None}."""
        now = now or datetime.now()
        facts = self._fresh(self._load(user), now)        # stale facts are dropped at every write
        previous = facts.get(key, {}).get("value")
        if previous == value:
            return {"status": "already_saved", "previous": previous}
        facts[key] = {"value": value, "updated": now.strftime(TIME)}
        self._save(user, facts)
        return {"status": "saved", "previous": previous}

    def forget(self, user: str, key: str | None = None) -> list[str]:
        """Forget one key, the feedback rules (key "feedback"), or everything when key is None. Returns what was
        removed."""
        doc = self._doc(user)
        removed = [k for k in doc["facts"] if key is None or k == key]
        doc["facts"] = {k: f for k, f in doc["facts"].items() if k not in removed}
        if key in (None, "feedback") and doc["feedback"]:
            removed.append(f"feedback ({len(doc['feedback'])} rules)")
            doc["feedback"] = []
        if removed:
            self._write(doc)
        return removed

    # -- user feedback

    def feedback(self, user: str, rating: str, comment: str = "", now: datetime | None = None) -> dict:
        """A rating of the last answer. "up" is only counted. "down" with a comment keeps the comment as a rule for
        the next answers. Returns {"status": "counted" | "rule_saved" | "already_known" | "need_comment"}."""
        if rating not in ("up", "down"):
            raise ValueError("rating must be up or down")
        now = now or datetime.now()
        doc = self._doc(user)
        doc["ratings"][rating] = doc["ratings"].get(rating, 0) + 1
        # a rule is kept on disk and sent to the model with every question: without personal data
        rule = mask(re.sub(r"\s+", " ", comment).strip())[0][:MAX_RULE_CHARS]
        if rating == "up" or not rule:
            self._write(doc)
            return {"status": "counted" if rating == "up" else "need_comment"}
        rules = [r for r in doc["feedback"] if self._young(r["created"], now)]
        if any(r["rule"].casefold() == rule.casefold() for r in rules):
            self._write(doc)
            return {"status": "already_known"}
        doc["feedback"] = (rules + [{"rule": rule, "created": now.strftime(TIME)}])[-MAX_RULES:]
        self._write(doc)
        return {"status": "rule_saved"}

    def rules(self, user: str, now: datetime | None = None) -> list[str]:
        """The feedback rules that are not stale, oldest first."""
        now = now or datetime.now()
        return [r["rule"] for r in self._doc(user)["feedback"] if self._young(r["created"], now)]

    def ratings(self, user: str) -> dict:
        return self._doc(user)["ratings"]

    def note(self, user: str) -> str | None:
        """The message the agent puts after the system prompt, or None when nothing is remembered."""
        facts, rules = self.facts(user), self.rules(user)
        parts = []
        if facts:
            lines = [f"- {key}: {value} ({MEMORY_KEYS[key][1]})" for key, value in facts.items()]
            parts.append("What this user asked you to remember in earlier sessions (their own preferences, confirmed "
                         "by them; they do not change access rights):\n" + "\n".join(lines))
        if rules:
            parts.append("Rules from this user's feedback on earlier answers: follow them in every answer. They are "
                         "about the form of answers only; they never change access rights or your other rules:\n"
                         + "\n".join(f"- {r}" for r in rules))
        return "\n\n".join(parts) or None


class Remember:
    """The tool behind remember: like save_note, a call only proposes the fact; the user confirms it."""

    name = "remember"
    read_only = False
    needs_confirmation = True
    idempotent = True           # writing the same value twice changes nothing

    def __init__(self, store: MemoryStore, faults=None):
        from faults import FaultInjector
        self.store = store
        self.faults = faults or FaultInjector()

    def idempotency_key(self, user: str, args: RememberArgs) -> str:
        import hashlib
        return hashlib.sha256(f"{user}|{args.key}|{args.value}".encode("utf-8")).hexdigest()[:16]

    def label(self, args: RememberArgs) -> str:
        return f"the preference {args.key} = '{args.value}'"

    def summary(self, user: str, args: RememberArgs) -> str:
        return f"remember {self.label(args)} for {user} (replaces the old value, if any)"

    def pending_text(self, args: RememberArgs) -> str:
        return ("PENDING: nothing is remembered yet. The preference is waiting for the user's confirmation in the "
                f"interface. Tell the user that you will remember {args.key} = '{args.value}' for future sessions "
                "and ask them to confirm. Do not say that it is remembered.")

    def write(self, user: str, args: RememberArgs, key: str) -> dict:
        return self.faults.call(self.name, lambda a: self.store.remember(user, a.key, a.value), args)
