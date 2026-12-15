"""The agent: one turn = the model and the tools in a loop, inside limits, with a trace of every step.

    agent = Agent.from_config()
    result = agent.turn("researcher-1", "What did section 11 of the 1885 Act make a crime?", Session())

The core knows nothing about the console or the web: an async front end awaits aturn(), a synchronous one (the CLI,
the task set) calls turn(). The model is called with the async client; a tool blocks, so it runs in a thread and the
event loop stays free for other requests. Every failure of a tool becomes a text the model reads ("ERROR: ..."),
never an exception of the agent.

Limits (config.toml [limits]) are checked before every model call. They bound the *search*: when the next search
step would not leave room for one more call, the agent stops searching and makes one final call without tools that
answers from what was already found and says the answer is partial. Inside one step (the model may ask for many tools
at once) every call is checked too: the quota of its tool and the time left; a call over a limit is skipped and the
model is told so. An answer cut by the output limit is marked as partial, not passed off as complete.
"""

import asyncio
import json
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from llm import ROOT, Reply, build_model, describe, load_config
from faults import TRANSIENT, FaultInjector
from guard import BLOCKED_ANSWER, check_question, clean_answer, clean_document, note_unknown_citations
from pii import mask
from memory import MemoryStore, Remember, language_of

LANGUAGE_NAMES = {"en": "English", "uk": "Ukrainian"}
from tools import (ARG_MODELS, ListDocuments, NoteStore, SaveNote, SearchCorpus, ToolFormatError, ToolRefused,
                   ToolResult, tool_specs)

PROMPTS = ROOT / "prompts"
# An Act in the corpus: "legislation/<year>_<name>__<version>#<n>" (the naming of HW2)
ACT_ID = re.compile(r"legislation/(\d{4})_[^\[\]\s]+")
AD_ID = re.compile(r"\d{4}_\d{2}_\d{3}")             # an ad of the MCP server: 1921_02_248


def critic_parts(text: str) -> dict[str, str]:
    """prompts/critic-*.txt: one paragraph per rule under [name], a common closing line under [end]. A file without
    sections is the single rule "acts" (critic-v1)."""
    parts = re.split(r"^\[(\w+)\]\s*$", text.strip(), flags=re.M)
    if len(parts) == 1:
        return {"acts": text.strip()}
    return {name: body.strip() for name, body in zip(parts[1::2], parts[2::2])}
TRACES = ROOT / "output" / "traces"
TRACE_LOCK = threading.Lock()          # the server answers several requests at once: one writer of the file at a time


def estimate_tokens(text: str) -> int:
    """Rough count without a tokenizer, on the safe side (English is about 4 characters per token)."""
    return len(text) // 3 + 1


@dataclass(frozen=True)
class Limits:
    max_steps: int = 8              # model calls per turn, the final summary included
    max_tokens: int = 60_000        # input + output tokens per turn
    max_usd: float = 0.03
    max_seconds: float = 120.0
    tool_timeout_s: float = 10.0
    tool_retries: int = 2           # extra attempts of a read-only tool on timeout / 503 / 429
    retry_backoff_s: tuple = (0.5, 1.0)     # pause before each retry
    max_repeats: int = 2            # the same tool with the same arguments
    summary_seconds: float = 15.0   # time kept for the final summary call
    # calls per turn for each tool separately, so that one tool (e.g. many searches) cannot use up the room that
    # another one needs later; a tool without a quota is limited only by the shared limits
    tool_calls: dict = field(default_factory=dict)


@dataclass
class Session:
    """Earlier questions and answers of one conversation (tool results are not kept: they belong to one turn),
    and the action with a side effect that waits for the user's confirmation, if any."""
    history: list[dict] = field(default_factory=list)
    pending: dict | None = None


# ---------------------------------------------------------------- one tool call

def call_with_timeout(fn, args, timeout: float):
    """Run fn(args) in a thread; TimeoutError if it takes longer. The thread itself cannot be killed: fine for
    read-only tools, and the reason why a tool with a side effect needs an idempotency key."""
    box: dict = {}

    def target():
        try:
            box["result"] = fn(args)
        except Exception as e:      # noqa: BLE001 - handed to the caller
            box["error"] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(f"no result after {timeout:g} s")
    if "error" in box:
        raise box["error"]
    return box["result"]


def validation_message(error: ValidationError) -> str:
    """'field: problem; field: problem' — what the model needs to fix the call."""
    problems = []
    for e in error.errors():
        where = ".".join(str(part) for part in e["loc"]) or "arguments"
        problems.append(f"{where}: {e['msg']}")
    return "; ".join(problems)


def execute(name: str, raw_args: str, tools: dict, timeout: float, retries: int = 0,
            backoff: tuple = ()) -> tuple[str, ToolResult, float]:
    """Run one tool call. Returns (status, result, seconds); status is "ok" or "error". Never raises.
    (The loop adds a third status, "skipped", for calls over a quota or the time limit.)

    A timeout, 503 or 429 is retried with pauses `backoff`, up to `retries` times, but only for a tool marked
    read_only: repeating a call with a side effect could do it twice. A changed response format is not retried: it
    fails the same way every time. After the last attempt the model is told that the source is unavailable."""
    started = time.perf_counter()

    def done(status: str, result: ToolResult) -> tuple[str, ToolResult, float]:
        return status, result, time.perf_counter() - started

    def failed(text: str, kind: str, attempts: int = 1) -> tuple[str, ToolResult, float]:
        return done("error", ToolResult(text, attempts=attempts, error_kind=kind))

    args, problem = parse_call(name, raw_args, tools)
    if problem:
        return failed(problem, "unknown_tool" if name not in tools else "bad_arguments")

    tool = tools[name]
    try:
        if hasattr(tool, "prepare"):
            tool.prepare()                      # one-time set-up, outside the timeout of the call
    except Exception as e:                      # noqa: BLE001
        return failed(f"ERROR: {name} could not start: {type(e).__name__}: {e}", "failed")
    allowed = retries if getattr(tool, "read_only", False) else 0
    try:
        result, attempts = call_with_retries(tool, args, timeout, allowed, backoff)
        result.attempts = attempts
        return done("ok", result)
    except TRANSIENT as e:
        attempts = getattr(e, "attempts", 1)
        kind = "timeout" if isinstance(e, TimeoutError) else "unavailable"
        return failed(f"ERROR: {name} is unavailable ({e}) after {attempts} attempt(s). Tell the user that this "
                      "source cannot be reached now and that they can try again later. Do not answer from memory.",
                      kind, attempts)
    except ToolRefused as e:        # an answer of the service (no access, not found): passed on, never retried
        return failed(f"ERROR: {e}", e.kind)
    except ToolFormatError as e:
        return failed(f"ERROR: {name} returned data in an unexpected format: {e}. The source is broken right "
                      "now: tell the user so. Do not guess the missing data and do not answer from memory.", "format")
    except Exception as e:          # noqa: BLE001 - any other failure of a tool becomes a text for the model
        return failed(f"ERROR: {name} failed: {type(e).__name__}: {e}", "failed")


def parse_call(name: str, raw_args: str, tools: dict):
    """(validated arguments, None) or (None, an ERROR text for the model)."""
    if name not in tools:
        return None, f"ERROR: unknown tool {name!r}. Available tools: {', '.join(tools)}"
    try:
        parsed = json.loads(raw_args or "{}")
    except ValueError as e:
        return None, f"ERROR: arguments are not valid JSON: {e}"
    model = ARG_MODELS.get(name)
    if model is None:               # a tool of the MCP server: the server validates the values against its schema
        check = getattr(tools[name], "check_args", None)
        return check(parsed) if check else (parsed, None)
    try:
        return model.model_validate(parsed), None
    except ValidationError as e:
        return None, f"ERROR: {validation_message(e)}"


def call_with_retries(fn, args, timeout: float, retries: int, backoff: tuple):
    """fn(args) with a timeout; timeout / 503 / 429 retried `retries` times with pauses. Returns (value, attempts);
    after the last attempt the error is raised with an `attempts` attribute."""
    for attempt in range(1, retries + 2):
        try:
            return call_with_timeout(fn, args, timeout), attempt
        except TRANSIENT as e:
            if attempt <= retries:
                time.sleep(backoff[min(attempt - 1, len(backoff) - 1)] if backoff else 0)
                continue
            e.attempts = attempt
            raise
    raise AssertionError("unreachable")


# ---------------------------------------------------------------- the agent

class Agent:
    def __init__(self, llm, system: str, partial_prompt: str, specs: list[dict], tools: dict, limits: Limits,
                 info: dict | None = None, faults: FaultInjector | None = None, access: dict | None = None,
                 critic_prompt: str = "", memory=None, history_tokens: int = 4000):
        self.llm = llm
        self.system = system
        self.partial_prompt = partial_prompt
        self.specs = specs
        self.tools = tools
        self.limits = limits
        self.info = info or {}      # model and prompt versions, written into every trace
        self.faults = faults or FaultInjector()     # shared by the tools: the task set sets it per task
        # access groups by user, from the host's configuration: {"default": [...], "users": {user: [...]}}
        self.access = access or {}
        self.critic_prompt = critic_prompt      # prompts/critic-<version>.txt; empty = no critic
        self.critic = critic_parts(critic_prompt) if critic_prompt else {}
        self.memory = memory                    # MemoryStore: long-term facts about the user (None = no memory)
        self.history_tokens = history_tokens    # budget of the earlier messages of the session
        self._runner: asyncio.Runner | None = None      # the event loop of turn(), made on first use

    @classmethod
    def from_config(cls, llm=None) -> "Agent":
        cfg = load_config()
        versions = cfg["prompts"]
        search = cfg["search"]
        faults = FaultInjector.from_env()
        faults.slow_seconds = float(cfg.get("limits", {}).get("tool_timeout_s", 10)) + 1   # "slow" outlasts the timeout
        notes = NoteStore(ROOT / cfg.get("notes", {}).get("dir", "output/notes"))
        mem = cfg.get("memory", {})
        memory = MemoryStore(ROOT / mem.get("dir", "output/memory"), mem.get("ttl_days", 180))
        tools = {"search_corpus": SearchCorpus(search["retrieval"], search["groups"], search.get("min_score"), faults,
                                              search.get("rerank_candidates")),
                 "list_documents": ListDocuments(search["groups"], faults=faults),
                 "save_note": SaveNote(notes, faults),
                 "remember": Remember(memory, faults)}
        limits = Limits(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.get("limits", {}).items()})
        specs = tool_specs(list(tools), versions["tools"])
        access = cfg.get("access", {})
        info = {"model": cfg["llm"].model, "endpoint": describe(cfg["llm"]), "prompts": versions}
        # The ads come from our own MCP server: its tools, descriptions and schemas are listed by the server. If it
        # does not start, the agent still works over the corpus and the trace says why the ads are missing.
        try:
            from mcp_client import McpPool
            pool = McpPool(log=ROOT / "output" / "logs" / "ads_server.log")
            default = access.get("default", ["public"])
            remote = pool.tools(default, faults)
            for tool in remote.values():
                tool.timeout = limits.tool_timeout_s
            specs += pool.specs(default)
            tools.update(remote)
            info["mcp"] = f"link-ads: {', '.join(remote)}"
        except Exception as e:      # noqa: BLE001
            info["mcp"] = f"link-ads unavailable: {type(e).__name__}: {e}"
            print(f"WARNING: the ads server did not start ({type(e).__name__}: {e}); working without the ads",
                  file=sys.stderr)
        # the faults of the models are their own: the task set replaces the faults of the tools for every task
        return cls(llm=llm or build_model(cfg, FaultInjector.from_env()),
                   system=(PROMPTS / f"system-{versions['system']}.txt").read_text(encoding="utf-8"),
                   partial_prompt=(PROMPTS / f"partial-{versions['partial']}.txt").read_text(encoding="utf-8"),
                   critic_prompt=(PROMPTS / f"critic-{versions['critic']}.txt").read_text(encoding="utf-8")
                   if versions.get("critic") else "",
                   specs=specs, tools=tools, limits=limits, info=info, faults=faults, access=access,
                   memory=memory, history_tokens=mem.get("history_tokens", 4000))

    # -- set-up

    def prepare(self) -> float:
        """One-time set-up of the tools before the first question: the search models (downloaded on the very first
        run) and the index. Done outside any turn, so that it never counts against the time limit of a question: on a
        clean clone the first question was stopped at 120 s while the models were downloading (2026-12-14).
        Returns the seconds spent."""
        started = time.perf_counter()
        for tool in self.tools.values():
            if hasattr(tool, "prepare"):
                tool.prepare()
        return time.perf_counter() - started

    # -- access

    def groups_for(self, user_id: str) -> list[str]:
        """The access groups of a user: from the configuration of the host, never from the conversation."""
        return list(self.access.get("users", {}).get(user_id, self.access.get("default", ["public"])))

    def tools_for(self, user_id: str) -> dict:
        """The tools of one turn: the tools of the MCP server bound to the user's groups (their own server)."""
        groups = self.groups_for(user_id)
        return {name: tool.bind(groups) if hasattr(tool, "bind") else tool for name, tool in self.tools.items()}

    # -- limits

    def stop_reason(self, trace: dict, next_input: int, seconds: float) -> str | None:
        """Why the agent must not start one more *search* step, or None. A step is allowed only if one more call
        (the final summary) still fits after it: hence the factor 2 and the step kept in reserve."""
        lim, c = self.limits, self.llm.config
        out = c.max_tokens                                  # the most a reply can add
        price_in, price_out = c.price_in_per_1m / 1_000_000, c.price_out_per_1m / 1_000_000
        tokens = trace["tokens_in"] + trace["tokens_out"]
        if len(trace["steps"]) + 2 > lim.max_steps:
            return "max_steps"
        if tokens + 2 * (next_input + out) > lim.max_tokens:
            return "max_tokens"
        if trace["usd"] + 2 * (next_input * price_in + out * price_out) > lim.max_usd:
            return "max_usd"
        if seconds + lim.summary_seconds > lim.max_seconds:
            return "max_seconds"
        return None

    def skip_reason(self, name: str, used: dict, seconds: float) -> str | None:
        """Why one tool call inside a step must not run, or None."""
        if seconds + self.limits.summary_seconds > self.limits.max_seconds:
            return f"time limit of this request ({self.limits.max_seconds:g} s) is reached; no more tool calls"
        quota = self.limits.tool_calls.get(name)
        if quota is not None and used.get(name, 0) >= quota:
            return (f"{name} quota ({quota} per request) is used up: answer from what you have; "
                    "other tools are still available")
        return None

    def repeated(self, name: str, raw_args: str, seen: dict) -> bool:
        """True if this exact call was already made max_repeats times in this turn."""
        try:
            key = name + json.dumps(json.loads(raw_args or "{}"), sort_keys=True)
        except ValueError:
            key = name + (raw_args or "")
        seen[key] = seen.get(key, 0) + 1
        return seen[key] > self.limits.max_repeats

    # -- one turn

    def turn(self, user_id: str, question: str, session: Session | None = None) -> dict:
        """aturn() for synchronous callers. All calls share one event loop: the connections of the async model
        client belong to the loop that opened them, so a new loop per call would break the second call."""
        if self._runner is None:
            self._runner = asyncio.Runner()
        return self._runner.run(self.aturn(user_id, question, session))

    async def aturn(self, user_id: str, question: str, session: Session | None = None, on_event=None,
                    trace_id: str | None = None) -> dict:
        """One question: the model and the tools in a loop until an answer. Returns the trace of the turn.

        `on_event(name, data)` (async) follows the turn while it runs: "step" after every tool call, "token" for the
        text of the answer as the model writes it, "reset" when that text turned out to precede more tool calls.
        Tokens are passed on only when no rule of the critic can rewrite the answer."""
        session = session or Session()
        started = time.perf_counter()
        # masked before anything else sees it: the model, the trace, the log, the history of the session
        question, personal = mask(question)
        messages = [{"role": "system", "content": self.system}]
        note = self.memory.note(user_id) if self.memory else None
        if note:
            messages.append({"role": "system", "content": note})
        history, dropped = trim_history(session.history, self.history_tokens)
        messages += [*history, {"role": "user", "content": question}]
        trace = {"trace_id": trace_id or uuid.uuid4().hex, "user": user_id, "question": question, "answer": None, "stop": None, "partial": False,
                 "steps": [], "sources": [], "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "seconds": 0.0,
                 "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **self.info}
        tools = self.tools_for(user_id)
        trace["groups"] = self.groups_for(user_id)
        if note:
            trace["memory"] = self.memory.facts(user_id)
            rules = self.memory.rules(user_id)
            if rules:
                trace["feedback_rules"] = rules
        if dropped:
            trace["history_dropped"] = dropped
        trace["pii"] = personal                 # the kinds of data that were masked, never the values
        trace["guardrails"] = []
        guard_seconds = time.perf_counter()
        blocked = check_question(question)
        guard_seconds = time.perf_counter() - guard_seconds
        seen: dict = {}                 # exact calls already made: name + arguments -> count
        used: dict = {}                 # executed calls per tool, for the quotas
        next_input = sum(estimate_tokens(m["content"]) for m in messages) + estimate_tokens(json.dumps(self.specs))

        if blocked:                             # refused before the model is called: it costs nothing
            trace["guardrails"].append({"rail": "input", "rule": blocked})
            trace["answer"], trace["stop"] = BLOCKED_ANSWER, "blocked"

        while not blocked:
            reason = self.stop_reason(trace, next_input, time.perf_counter() - started)
            if reason:
                await self.finish_partial(messages, trace, reason, started)
                break
            live = on_event is not None and not self.critic_may_fire(trace, user_id)
            if on_event is not None:
                trace["stream"] = "live" if live else "checked"      # which path the last model call took
            try:
                if live:
                    reply = await self.llm.chat(messages, self.specs,
                                                on_token=lambda text: on_event("token", {"text": text}))
                else:
                    reply = await self.llm.chat(messages, self.specs)
            except Exception as e:      # noqa: BLE001 - the model is unreachable even after its retries
                trace["stop"], trace["partial"] = f"llm_error: {type(e).__name__}", True
                trace["answer"] = self.fallback_answer(trace)
                break
            step = self.record(trace, reply)
            messages.append(reply.as_message())
            if not reply.tool_calls:
                trace["answer"], trace["stop"] = reply.content, "answer"
                if reply.finish_reason == "length":
                    trace["stop"], trace["partial"] = "max_output_tokens", True
                    trace["answer"] = self.mark_cut(reply.content)
                else:
                    await self.critique(messages, trace, next_input + reply.output_tokens, started, user_id)
                break
            if live and reply.content:
                await on_event("reset", {})     # that text was a remark before the tool calls, not the answer
            added = 0
            for call in reply.tool_calls:
                skip = self.skip_reason(call.name, used, time.perf_counter() - started)
                if skip:
                    status, result, seconds = "skipped", ToolResult(f"ERROR: skipped: {skip}", error_kind="skipped"), 0.0
                elif self.repeated(call.name, call.arguments, seen):
                    status, result, seconds = "error", ToolResult(
                        f"ERROR: {call.name} was already called {self.limits.max_repeats} times with these arguments "
                        "in this request. Use the results you have, or change the query.", error_kind="repeat"), 0.0
                elif getattr(self.tools.get(call.name), "needs_confirmation", False):
                    (status, result), seconds = self.propose(call.name, call.arguments, user_id, session), 0.0
                    if status == "pending":
                        # the quota counts proposed actions; a call rejected for its arguments must not use it up,
                        # or the model could not send the corrected call (seen on 2026-12-13)
                        used[call.name] = used.get(call.name, 0) + 1
                        trace["pending_action"] = session.pending
                else:
                    status, result, seconds = await asyncio.to_thread(
                        execute, call.name, call.arguments, tools, self.limits.tool_timeout_s,
                        self.limits.tool_retries, self.limits.retry_backoff_s)
                    used[call.name] = used.get(call.name, 0) + 1
                checked = time.perf_counter()
                result.text, fired = clean_document(result.text)    # a document must not give instructions
                guard_seconds += time.perf_counter() - checked
                trace["guardrails"] += [{"rail": "document", "rule": rule, "tool": call.name} for rule in fired]
                step["tool_calls"].append({"name": call.name, "arguments": call.arguments, "status": status,
                                           "seconds": round(seconds, 2), "attempts": result.attempts,
                                           "error_kind": result.error_kind, "sources": result.sources,
                                           "result": result.text[:300],
                                           **({"stages": {k: round(v, 3) for k, v in result.stages.items()}}
                                              if result.stages else {})})
                for source in result.sources:
                    if source not in trace["sources"]:
                        trace["sources"].append(source)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result.text})
                if on_event is not None:
                    await on_event("step", {"n": step["n"], "tool": call.name, "status": status})
                added += estimate_tokens(result.text)
            next_input = reply.input_tokens + reply.output_tokens + added

        self.mark_skipped(trace)
        if trace["answer"] and not blocked:
            checked = time.perf_counter()
            self.check_answer(messages, trace)
            guard_seconds += time.perf_counter() - checked
        trace["seconds"] = round(time.perf_counter() - started, 2)
        trace["usd"] = round(trace["usd"], 6)
        trace["stages"] = {**stage_seconds(trace), "guardrails": round(guard_seconds, 3)}
        if trace["answer"] and not blocked:     # a refused question must not stay in the history of the session
            session.history += [{"role": "user", "content": question},
                                {"role": "assistant", "content": trace["answer"]}]
        return trace

    # -- the check of the output

    @staticmethod
    def check_answer(messages: list[dict], trace: dict) -> None:
        """The output guardrail: what leaves the service is checked by code, whatever the model wrote."""
        seen = "\n".join(m["content"] for m in messages if m["role"] in ("user", "tool"))
        answer, fired = clean_answer(trace["answer"], seen)
        answer, personal = mask(answer)
        answer, unknown = note_unknown_citations(answer, trace["sources"])
        fired += ["personal_data"] * bool(personal) + ["unknown_citation"] * bool(unknown)
        trace["guardrails"] += [{"rail": "output", "rule": rule} for rule in fired]
        trace["answer"] = answer

    # -- actions with a side effect: proposed by the model, confirmed by the user

    def propose(self, name: str, raw_args: str, user_id: str, session: Session) -> tuple[str, ToolResult]:
        """The model asked for an action with a side effect: nothing is done yet. The validated action waits in the
        session for the user's confirmation; the model is told to describe it and ask."""
        args, problem = parse_call(name, raw_args, self.tools)
        if problem:
            # The hint depends on the problem. A missing title or text must come from the user: ask, do not invent.
            # An unknown argument is the model's own mistake: drop it and call again (first runs on 2026-12-13
            # added "chunk_ids", and a general "ask the user" hint made the model ask the user for chunk ids).
            allowed = ", ".join(ARG_MODELS[name].model_fields)
            if "Field required" in problem:
                hint = " Ask the user for what is missing; do not invent it."
            else:
                hint = f" Fix the call yourself: the only arguments are {allowed}."
            return "error", ToolResult(problem + hint, error_kind="bad_arguments")
        tool = self.tools[name]
        key = tool.idempotency_key(user_id, args)
        session.pending = {"id": key[:8], "tool": name, "key": key, "user": user_id, "args": args.model_dump(),
                           "label": tool.label(args), "summary": tool.summary(user_id, args)}
        return "pending", ToolResult(tool.pending_text(args))

    def confirm(self, user_id: str, session: Session, approve: bool) -> dict:
        """The user's answer to the pending action. Runs the tool only on approval; a write is retried after a
        timeout or 503, which is safe because the idempotency key prevents a second note."""
        pending = session.pending
        if pending is None or pending["user"] != user_id:
            return {"status": "nothing_pending", "message": "There is no action waiting for confirmation."}
        session.pending = None
        if not approve:
            message = f"Not saved: {pending['label']} was cancelled by the user."
            session.history.append({"role": "assistant", "content": f"[{message}]"})
            return {"status": "cancelled", "action": pending, "attempts": 0, "message": message}
        tool = self.tools[pending["tool"]]
        args = ARG_MODELS[pending["tool"]].model_validate(pending["args"])
        try:
            outcome, attempts = call_with_retries(lambda a: tool.write(user_id, a, pending["key"]), args,
                                                  self.limits.tool_timeout_s, self.limits.tool_retries,
                                                  self.limits.retry_backoff_s)
        except Exception as e:      # noqa: BLE001 - the write may or may not have happened: say so
            attempts = getattr(e, "attempts", 1)
            message = (f"{pending['label'].capitalize()} could not be confirmed as saved ({e}). Repeating the "
                       "confirmation is safe: the same action is never done twice.")
            session.pending = pending           # can be confirmed again with the same key
            return {"status": "error", "action": pending, "attempts": attempts, "message": message}
        # "already_saved" on a retry means our own first attempt wrote it and its answer was lost: it is this save
        status = "saved" if outcome["status"] == "saved" or attempts > 1 else "already_saved"
        message = (f"Saved: {pending['label']}." if status == "saved"
                   else f"Already saved earlier: {pending['label']} (no duplicate).")
        session.history.append({"role": "assistant", "content": f"[{message}]"})
        return {"status": status, "store_status": outcome["status"], "action": pending, "attempts": attempts,
                "message": message}

    # -- the critic: a rule of the assignment checked in code, not left to the prompt

    @staticmethod
    def acts_not_cited(trace: dict) -> tuple[list[str], list[str]] | None:
        """(years of Acts the answer cites, years of Acts found) when the found Acts are of several years but the
        answer cites Acts of one year only; otherwise None. A later Act may change an earlier one (the 1922 Act
        removed a defence of the 1885 Act), and the assignment asks to name the conflict with both sources: the
        prompt rule alone was followed in about half of the runs (2026-12-13)."""
        # only chunks the search returned ("...#12"): ids of the catalogue (list_documents) name whole documents the
        # model has not read (seen on Haiku 2026-12-14: the critic fired on the catalogue and its note leaked into
        # the answer)
        found = sorted({m.group(1) for s in trace["sources"] if "#" in s for m in [ACT_ID.match(s)] if m})
        cited = sorted(set(re.findall(r"\[legislation/(\d{4})_", trace["answer"] or "")))
        if len(found) < 2 or len(cited) != 1:
            return None
        return cited, found

    @staticmethod
    def ads_not_cited(trace: dict) -> list[str] | None:
        """The ads a tool returned, when the answer cites none of them; otherwise None. With an unrelated change of
        the request (a new tool in the list) the model went back to writing 1921-02-121 instead of [1921_02_121]
        (2026-12-13). Refusals return no ads, so they never trigger it."""
        found = [s for s in trace["sources"] if AD_ID.fullmatch(s)]
        cited = set(re.findall(r"\[(\d{4}_\d{2}_\d{3})\]", trace["answer"] or ""))
        return found if found and not cited else None

    def wrong_language(self, user_id: str, answer: str) -> str | None:
        """The remembered language when the answer is in another one; otherwise None. The rule of the prompt and the
        place of the memory note did not win over the language of the question (t29, 0 of 2 twice, 2026-12-13)."""
        wanted = self.memory.facts(user_id).get("language") if self.memory else None
        return wanted if wanted and answer and language_of(answer) != wanted else None

    def critic_may_fire(self, trace: dict, user_id: str) -> bool:
        """Could a rule of the critic rewrite the next answer? Known before the model writes it, because the rules
        depend on what was found and on the remembered language. While this is True nothing is streamed live: the
        reader must not see a text that may still be changed."""
        acts = {m.group(1) for s in trace["sources"] if "#" in s for m in [ACT_ID.match(s)] if m}
        return (("acts" in self.critic and len(acts) >= 2)
                or ("ads" in self.critic and any(AD_ID.fullmatch(s) for s in trace["sources"]))
                or ("language" in self.critic and bool(self.memory and self.memory.facts(user_id).get("language"))))

    async def critique(self, messages: list[dict], trace: dict, next_input: int, started: float,
                       user_id: str = "") -> None:
        """At most one revision of the answer, when a rule of the critic finds a gap: Acts of one year cited while
        Acts of other years were found, or ads used without citations. All gaps go into one note, so the rules do
        not compete for calls. No tools: the answer is rewritten from what was already found. Skipped when the
        limits leave no room."""
        notes, info = [], {}
        acts = self.acts_not_cited(trace) if "acts" in self.critic else None
        if acts:
            cited, found = acts
            others = [s for s in trace["sources"] if "#" in s and (m := ACT_ID.match(s)) and m.group(1) not in cited]
            notes.append(self.critic["acts"].format(cited=cited[0], others=", ".join(others[:6]),
                                                    other_years=", ".join(y for y in found if y not in cited)))
            info.update(cited_years=cited, found_years=found)
        ads = self.ads_not_cited(trace) if "ads" in self.critic else None
        if ads:
            notes.append(self.critic["ads"].format(ads=", ".join(ads[:6]), first_ad=ads[0],
                                                   first_ad_dashed=ads[0].replace("_", "-")))
            info["uncited_ads"] = ads[:6]
        language = self.wrong_language(user_id, trace["answer"] or "") if "language" in self.critic else None
        if language:
            notes.append(self.critic["language"].format(language=LANGUAGE_NAMES.get(language, language)))
            info["language"] = language
        if not notes:
            return
        trace["critic"] = {"rules": [r for r, hit in (("acts", acts), ("ads", ads), ("language", language)) if hit],
                           **info, "revised": False}
        if self.stop_reason(trace, next_input, time.perf_counter() - started):
            trace["critic"]["skipped"] = "limits"
            return
        if self.critic.get("end") and not language:     # "keep the language" must not undo the language rule
            notes.append(self.critic["end"])
        note = "\n\n".join(notes)
        try:
            reply = await self.llm.chat(messages + [{"role": "system", "content": note}], tools=None)
        except Exception:               # noqa: BLE001 - the first answer stays
            trace["critic"]["skipped"] = "llm_error"
            return
        self.record(trace, reply, kind="critic")
        if reply.content and reply.finish_reason != "length":
            trace["answer"] = reply.content
            trace["critic"]["revised"] = True

    def record(self, trace: dict, reply: Reply, kind: str = "search") -> dict:
        trace["tokens_in"] += reply.input_tokens
        trace["tokens_out"] += reply.output_tokens
        trace["usd"] += reply.cost_usd
        if reply.fallback:
            trace["fallback"] = True            # at least one step was answered by the spare model
        step = {"n": len(trace["steps"]) + 1, "kind": kind, "tokens_in": reply.input_tokens,
                "tokens_out": reply.output_tokens, "usd": round(reply.cost_usd, 6),
                "seconds": round(reply.latency_s, 2), "attempts": reply.attempts,
                "finish": reply.finish_reason, "fallback": reply.fallback, "billed_usd": reply.billed_usd,
                "cached_tokens": reply.cached_tokens, "tool_calls": []}
        trace["steps"].append(step)
        return step

    async def finish_partial(self, messages: list[dict], trace: dict, reason: str, started: float) -> None:
        """The limit is reached: one call without tools, answering from what was found, marked as partial."""
        trace["stop"], trace["partial"] = reason, True
        if time.perf_counter() - started > self.limits.max_seconds - 1:
            trace["answer"] = self.fallback_answer(trace)
            return
        note = self.partial_prompt.format(reason=reason)
        try:
            reply = await self.llm.chat(messages + [{"role": "system", "content": note}], tools=None)
        except Exception:               # noqa: BLE001
            trace["answer"] = self.fallback_answer(trace)
            return
        self.record(trace, reply, kind="partial_summary")
        trace["answer"] = reply.content or self.fallback_answer(trace)
        if reply.content and reply.finish_reason == "length":
            trace["answer"] = self.mark_cut(reply.content)

    @staticmethod
    def mark_skipped(trace: dict) -> None:
        """Tool calls skipped by a quota or the time limit make the answer partial, whatever the model wrote:
        the flag is set by code and the skipped calls are listed under the answer, so nothing passes as complete."""
        skipped = [c for step in trace["steps"] for c in step["tool_calls"] if c["status"] == "skipped"]
        if not skipped or not trace["answer"]:
            return
        trace["partial"] = True
        trace["skipped_calls"] = len(skipped)
        listed = "\n".join(f"- {c['name']} {c['arguments']}" for c in skipped[:30])
        more = f"\n- ... and {len(skipped) - 30} more" if len(skipped) > 30 else ""
        trace["answer"] += (f"\n\n[Partial: {len(skipped)} tool calls were not run because of the limits of this "
                            f"request:\n{listed}{more}]")

    def mark_cut(self, text: str) -> str:
        return (f"{text}\n\n[The answer was cut at the output limit of {self.llm.config.max_tokens} tokens: "
                "it is incomplete.]")

    @staticmethod
    def fallback_answer(trace: dict) -> str:
        """No model call possible: say so and list what was found."""
        found = "\n".join(f"- [{s}]" for s in trace["sources"]) or "- nothing yet"
        return (f"The request was stopped ({trace['stop']}) before an answer was written. "
                f"Sources found so far:\n{found}")


def stage_seconds(trace: dict) -> dict[str, float]:
    """Where the time of a turn went. "tools" is every tool call without the two stages of the search."""
    calls = [call for step in trace["steps"] for call in step["tool_calls"]]
    stages = {"model": sum(step["seconds"] for step in trace["steps"]),
              "retrieval": sum(call.get("stages", {}).get("retrieval", 0.0) for call in calls),
              "rerank": sum(call.get("stages", {}).get("rerank", 0.0) for call in calls)}
    stages["tools"] = max(sum(call["seconds"] for call in calls) - stages["retrieval"] - stages["rerank"], 0.0)
    return {name: round(seconds, 3) for name, seconds in stages.items()}


def trim_history(history: list[dict], budget: int) -> tuple[list[dict], int]:
    """The latest messages of the session that fit in `budget` tokens; older ones are dropped whole. The kept part
    starts with a question of the user, never with an answer cut from its question. Returns (kept, dropped)."""
    kept, used = [], 0
    for message in reversed(history):
        cost = estimate_tokens(message["content"])
        if used + cost > budget:
            break
        kept.insert(0, message)
        used += cost
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    return kept, len(history) - len(kept)


def save_trace(trace: dict, folder: Path = TRACES) -> Path:
    """Append the trace as one JSON line to output/traces/<date>.jsonl."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{trace['started_at'][:10]}.jsonl"
    with TRACE_LOCK, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")
    return path
