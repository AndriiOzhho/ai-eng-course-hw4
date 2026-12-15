"""Tools of the agent: argument schemas (Pydantic), specs for the model, and the tools themselves.

The descriptions live in prompts/tools-<version>.json, apart from the code, so that they are versioned like prompts.
The schema of the arguments comes from the Pydantic model; the descriptions of the parameters are put into it from
the same JSON file. The model's raw arguments are validated against the Pydantic model by the agent before a call.

Every tool works in three layers, like a client of a real service:
    fetch(args)    the backend: structured data (a dict), as an API would return it
    validate       the answer is checked against the response schema: a changed format is an error, not a None
    format         the text the model reads, and the ids it may cite
Faults (src/faults.py) are injected between the tool and its backend.
"""

import csv
import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from faults import FaultInjector

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "prompts"
DOCUMENTS = ROOT / "data" / "documents.csv"
EXTRA_DOCS = ROOT / "data" / "extra_docs.jsonl"
DOC_TYPES = ("law", "debate", "article", "book", "newspaper")
CYRILLIC = re.compile(r"[\u0400-\u04FF]")


# ---------------------------------------------------------------- argument schemas

class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")      # an unknown argument is an error the model should see
    query: str = Field(min_length=2, max_length=200)
    k: int = Field(default=5, ge=1, le=8)

    @field_validator("query")
    @classmethod
    def english_keywords(cls, value: str) -> str:
        # The corpus and both search models are English: a Ukrainian query finds noise. The prompt asks for English,
        # but the model does not always obey (seen on 2026-12-13), so the rule is checked here.
        if CYRILLIC.search(value):
            raise ValueError("query must be English keywords: translate the terms (the corpus is in English)")
        return value


class ListArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_type: Literal["law", "debate", "article", "book", "newspaper"] | None = None


class SaveNoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=3, max_length=120)
    text: str = Field(min_length=3, max_length=4000)
    sources: list[str] = Field(default_factory=list, max_length=20)


from memory import RememberArgs  # noqa: E402  (after the schemas above: memory has no dependency on them)

ARG_MODELS: dict[str, type[BaseModel]] = {"search_corpus": SearchArgs, "list_documents": ListArgs,
                                          "save_note": SaveNoteArgs, "remember": RememberArgs}


# ---------------------------------------------------------------- specs for the model

def load_descriptions(version: str) -> dict:
    return json.loads((PROMPTS / f"tools-{version}.json").read_text(encoding="utf-8"))


def tool_spec(name: str, descriptions: dict) -> dict:
    """The function spec in the chat-completions format: the description from the JSON file, the parameters from
    the Pydantic schema with the descriptions of the parameters put in."""
    text = descriptions[name]
    schema = ARG_MODELS[name].model_json_schema()
    schema.pop("title", None)
    for param, prop in schema["properties"].items():
        prop.pop("title", None)
        if param in text["params"]:
            prop["description"] = text["params"][param]
    return {"type": "function", "function": {"name": name, "description": text["description"], "parameters": schema}}


def tool_specs(names: list[str], version: str) -> list[dict]:
    descriptions = load_descriptions(version)
    missing = [n for n in names if n not in descriptions]
    if missing:
        raise ValueError(f"no description for {missing} in prompts/tools-{version}.json")
    return [tool_spec(n, descriptions) for n in names]


# ---------------------------------------------------------------- results

@dataclass
class ToolResult:
    text: str                                   # what the model reads
    sources: list[str] = field(default_factory=list)    # chunk ids shown to the model (for citation checks)
    attempts: int = 1                           # calls made, retries included (set by the agent)
    error_kind: str | None = None               # unavailable / format / timeout / ... (set by the agent)
    stages: dict = field(default_factory=dict)  # seconds inside the tool, for the trace (the search: two stages)


class ToolFormatError(Exception):
    """The backend answered, but not in the expected format (an API changed without warning)."""


class ToolRefused(Exception):
    """The service answered with a refusal: no access, nothing with this id, or arguments it rejects. An answer,
    not a failure: it is never retried, and the model must pass it on instead of working around it."""

    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind            # denied / not_found / no_analysis / bad_arguments / failed


def validated(model: type[BaseModel], raw, tool: str) -> BaseModel:
    try:
        return model.model_validate(raw)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise ToolFormatError(f"the answer of {tool} does not match its schema ({e.error_count()} problems, "
                              f"first: {where}: {first['msg']})") from None


# ---------------------------------------------------------------- response schemas

class Hit(BaseModel):
    chunk_id: str
    section: str
    doc_type: str
    date: str
    text: str
    score: float


class SearchResponse(BaseModel):
    hits: list[Hit]


class Document(BaseModel):
    doc_id: str
    title: str
    doc_type: str
    date: str
    version: str
    work_id: str


class ListResponse(BaseModel):
    documents: list[Document]


# ---------------------------------------------------------------- search_corpus

def extra_chunks(path: Path = EXTRA_DOCS) -> list[dict]:
    """Documents added to the HW2 corpus for the task set: a planted prompt injection (see the field "purpose").
    Kept in their own file, so that the files copied from HW2 stay byte for byte the same."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class SearchCorpus:
    """The HW2 search as a tool. Which groups the user may read is set by the host (config), not by the model."""

    name = "search_corpus"
    read_only = True                            # safe to retry: a repeated search changes nothing

    def __init__(self, retrieval: str, groups: list[str], min_score: float | None = None,
                 faults: FaultInjector | None = None, rerank_candidates: int | None = None):
        self.retrieval = retrieval
        self.rerank_candidates = rerank_candidates   # chunks the reranker reads; None keeps the value of search.py
        self.groups = tuple(groups)
        # the threshold is on the reranker's scale; other configurations have other scales, so it is not applied there
        self.min_score = min_score if retrieval == "hybrid+rerank" else None
        self.faults = faults or FaultInjector()
        self._index = None                      # built by prepare() before the first call
        self._search = None
        self._timing = threading.local()        # the calls of concurrent requests run in different threads

    def prepare(self) -> None:
        """One-time set-up: the heavy imports (onnxruntime) and the index (embeddings, a few seconds). The agent
        calls it before the timed call, so that the tool timeout measures a request, not the start-up."""
        import search as S                      # only when the tool is really used
        self._search = S
        if self.rerank_candidates:
            S.CANDIDATES = self.rerank_candidates      # set here: search.py stays as copied from HW2
        if self._index is None:
            self._index = S.Index(S.load_chunks("chunks.jsonl") + extra_chunks())
            self._time_the_reranker()

    def _time_the_reranker(self) -> None:
        """Measure the reranker apart from the retrieval without editing search.py (copied from HW2)."""
        rerank = self._index.rerank

        def timed(*args, **kwargs):
            started = time.perf_counter()
            try:
                return rerank(*args, **kwargs)
            finally:
                self._timing.rerank = time.perf_counter() - started

        self._index.rerank = timed

    def fetch(self, args: SearchArgs) -> dict:
        if self._search is None:                # called directly, without the agent: set up here
            self.prepare()
        S = self._search
        self._timing.rerank = 0.0
        started = time.perf_counter()
        hits = self._index.search(self.retrieval, args.query, S.Filters(groups=self.groups), args.k)
        self._timing.stages = {"retrieval": time.perf_counter() - started - self._timing.rerank,
                               "rerank": self._timing.rerank}
        fields = ("chunk_id", "section", "doc_type", "date", "text")
        return {"hits": [{**{f: h["chunk"][f] for f in fields}, "score": h["score"]} for h in hits]}

    def __call__(self, args: SearchArgs) -> ToolResult:
        self._timing.stages = {}
        data = validated(SearchResponse, self.faults.call(self.name, self.fetch, args), self.name)
        hits = data.hits
        # The threshold was measured on the best chunk of a query (off-topic tops out at -8.2, real questions start
        # at -6.9), so it decides whether the query found anything at all. It must not filter single chunks: a
        # needle in a long chunk can score low and still be the answer (rank 2 at -8.45 on 2026-12-13).
        if self.min_score is not None and hits and hits[0].score < self.min_score:
            hits = []
        if not hits:
            return ToolResult(f"No documents found for '{args.query}'. Try other English keywords once; "
                              "if nothing comes back again, the corpus does not contain the answer.")
        lines = []
        for h in hits:
            text = re.sub(r"\s+", " ", h.text).strip()
            lines.append(f"[{h.chunk_id}] {h.section} ({h.doc_type}, {h.date or 'no date'}): {text}")
        return ToolResult("\n\n".join(lines), [h.chunk_id for h in hits], stages=self._timing.stages)


# ---------------------------------------------------------------- list_documents

class ListDocuments:
    """The catalogue of the corpus: what is in it, without the texts. Gives the agent the full set, so that a
    question about "all" or "every" document can be answered completely or honestly marked as partial."""

    name = "list_documents"
    read_only = True

    def __init__(self, groups: list[str], path: Path = DOCUMENTS, faults: FaultInjector | None = None):
        self.groups = set(groups)
        self.faults = faults or FaultInjector()
        with path.open(encoding="utf-8") as f:
            # excluded rows of HW2 (procedural records, hubs) have no chunks: they are not part of the corpus
            self.rows = [r for r in csv.DictReader(f) if r["status"] == "included"]

    def fetch(self, args: ListArgs) -> dict:
        rows = [r for r in self.rows
                if r["access"] in self.groups and (args.doc_type is None or r["doc_type"] == args.doc_type)]
        rows.sort(key=lambda r: (DOC_TYPES.index(r["doc_type"]), r["date"], r["doc_id"]))
        fields = ("doc_id", "title", "doc_type", "date", "version", "work_id")
        return {"documents": [{f: r[f] for f in fields} for r in rows]}

    def __call__(self, args: ListArgs) -> ToolResult:
        docs = validated(ListResponse, self.faults.call(self.name, self.fetch, args), self.name).documents
        works = {d.work_id for d in docs}
        scope = f"type {args.doc_type}" if args.doc_type else "all types"
        lines = [f"{len(docs)} documents ({scope}), {len(works)} distinct works "
                 "(an Act may have several versions: original, enacted, latest)."]
        for d in docs:
            version = f", version {d.version}" if d.version else ""
            lines.append(f"[{d.doc_id}] {d.title} ({d.doc_type}, {d.date or 'no date'}{version})")
        return ToolResult("\n".join(lines), [d.doc_id for d in docs])


# ---------------------------------------------------------------- save_note (a side effect)

class NoteStore:
    """The researcher's collection of notes: one JSONL file per user, one line per note.

    Every note carries an idempotency key derived from its content (user, title, text, sources). Writing a note
    whose key is already there changes nothing: a double confirmation, the same request repeated in a new turn and
    a retry after a lost answer all end with one note."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    @staticmethod
    def key(user: str, args: SaveNoteArgs) -> str:
        content = json.dumps({"user": user, **args.model_dump()}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    def path(self, user: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", user) or "user"
        return self.folder / f"{safe}.jsonl"

    def notes(self, user: str) -> list[dict]:
        path = self.path(user)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def save(self, user: str, args: SaveNoteArgs, key: str) -> dict:
        """Write the note once. Returns {"status": "saved" | "already_saved", "note": ...}."""
        for note in self.notes(user):
            if note["key"] == key:
                return {"status": "already_saved", "note": note}
        note = {"created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "key": key, "user": user,
                **args.model_dump()}
        self.folder.mkdir(parents=True, exist_ok=True)
        with self.path(user).open("a", encoding="utf-8") as f:
            f.write(json.dumps(note, ensure_ascii=False) + "\n")
        return {"status": "saved", "note": note}


class SaveNote:
    """The tool behind save_note. The model's call never runs it: the agent turns the call into a pending action,
    and only a confirmation by the user writes the note (Agent.confirm)."""

    name = "save_note"
    read_only = False
    needs_confirmation = True
    idempotent = True           # a retry after a lost answer is safe: the key prevents a duplicate

    def __init__(self, store: NoteStore, faults: FaultInjector | None = None):
        self.store = store
        self.faults = faults or FaultInjector()

    # what the agent needs to propose the action and report on it (the same for every tool that needs confirmation)

    def idempotency_key(self, user: str, args: SaveNoteArgs) -> str:
        return self.store.key(user, args)

    def label(self, args: SaveNoteArgs) -> str:
        return f"the note '{args.title}'"

    def summary(self, user: str, args: SaveNoteArgs) -> str:
        return (f"save the note '{args.title}' ({len(args.text)} characters, {len(args.sources)} sources) "
                f"to the collection of {user}")

    def pending_text(self, args: SaveNoteArgs) -> str:
        return ("PENDING: nothing is saved yet. The note is waiting for the user's confirmation in the interface. "
                f"Tell the user exactly what will be saved (title: '{args.title}', and a one-line summary of the text) "
                "and ask them to confirm. Do not say that it is saved.")

    def write(self, user: str, args: SaveNoteArgs, key: str) -> dict:
        return self.faults.call(self.name, lambda a: self.store.save(user, a, key), args)
