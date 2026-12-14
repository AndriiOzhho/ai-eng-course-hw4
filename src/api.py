"""The HTTP API of the agent.

    python -m uvicorn api:app --app-dir src          # documentation of the endpoints: http://127.0.0.1:8000/docs

Every request carries X-API-Key. API_KEYS in .env names the user of every key ("key1:researcher,key2:archivist");
the access groups of a user come from config.toml, never from the request. One request is one question: the API
keeps no conversation.

A question passes: key -> requests per minute -> cache -> budget of the day -> the agent. Redis (REDIS_URL) holds the
counters, the cached answers and the background jobs.
"""

import asyncio
import hashlib
import json
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

import redis.asyncio as aioredis
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent
from redis.exceptions import RedisError

import cache
import jobs
import quota
from agent import Agent, Session, save_trace
from alerts import ModelFailureAlert
from llm import ROOT, FallbackLLM, find_env, load_config
from metrics import Metrics
from pii import mask
from schemas import (AskRequest, AskResponse, ConfirmRequest, ConfirmResponse, JobAccepted, JobStatus, PendingAction,
                     Usage)

log = logging.getLogger("uvicorn.error")


class PendingActions:
    """Proposed actions waiting for the user's confirmation, in the memory of the process: a restart forgets them,
    and nothing has been done yet, so the user simply asks again."""

    def __init__(self):
        self._waiting: dict[tuple[str, str], dict] = {}

    def put(self, pending: dict) -> None:
        self._waiting[pending["user"], pending["id"]] = pending

    def take(self, user: str, action_id: str) -> dict | None:
        """The action of this user, removed from the store; None for an unknown id or another user's action."""
        return self._waiting.pop((user, action_id), None)


# ---------------------------------------------------------------- what the endpoints depend on

def api_keys() -> dict[str, str]:
    """{key: user} from API_KEYS. Empty means that nobody gets in."""
    pairs = (item.strip().partition(":") for item in os.getenv("API_KEYS", "").split(","))
    return {key: user for key, _, user in pairs if key and user}


@dataclass(frozen=True)
class Caller:
    user: str
    key_id: str         # a hash of the key: what Redis counts by, so that the key itself is not stored there


def current_caller(request: Request, x_api_key: str = Header(default="")) -> Caller:
    for key, user in api_keys().items():
        if secrets.compare_digest(key.encode(), x_api_key.encode()):
            request.state.user = user                       # for the log of the request
            return Caller(user, hashlib.sha256(key.encode()).hexdigest()[:16])
    raise HTTPException(status_code=401, detail="Unknown or missing X-API-Key")


@dataclass(frozen=True)
class ApiSettings:
    """[api] of config.toml."""
    requests_per_minute: int = 20
    daily_usd_per_key: float = 1.0
    cache_ttl_s: int = 3600
    job_ttl_s: int = 86400


SETTINGS = ApiSettings(**load_config().get("api", {}))

MODEL_DOWN = "The language model is unavailable at the moment. Please try again later."
RETRY_AFTER_S = 30


class Observer:
    """Around every request: one trace id (in the log, in the trace of the agent and in the X-Trace-Id header), one
    line of JSON in the log and the numbers of the request. Plain ASGI, so that a stream is timed to its last byte and
    a background job is not counted into the request that started it."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        metrics: Metrics = scope["app"].state.metrics
        state = scope.setdefault("state", {})
        state["trace_id"] = uuid.uuid4().hex
        started, status, finished = time.perf_counter(), 500, False

        def finish():
            nonlocal finished
            finished = True
            seconds = time.perf_counter() - started
            route = scope.get("route")                      # the template ("/jobs/{job_id}"), not the path
            endpoint = getattr(route, "path", "unmatched")
            metrics.in_progress.dec()
            metrics.requests.labels(endpoint, str(status)).inc()
            metrics.request_seconds.labels(endpoint).observe(seconds)
            log.info(json.dumps({"trace_id": state["trace_id"], "method": scope["method"], "endpoint": endpoint,
                                 "status": status, "seconds": round(seconds, 3), "user": state.get("user")}))

        async def observed_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {**message, "headers": [*message["headers"],
                                                  (b"x-trace-id", state["trace_id"].encode())]}
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                finish()

        metrics.in_progress.inc()
        try:
            await self.app(scope, receive, observed_send)
        finally:
            if not finished:                                # the client left or the app broke
                finish()


def watch(app: FastAPI, llm) -> None:
    """Connect the model to the counters and the alert. The alert watches the main model only: answers of the spare
    one must not hide that the main one is down."""
    if isinstance(llm, FallbackLLM):
        llm.primary.on_attempt = watch_model(app)
        llm.fallback.on_attempt = app.state.metrics.model_call
    else:
        llm.on_attempt = watch_model(app)


def watch_model(app: FastAPI):
    """What the model client calls after every attempt: the counters and the alert."""
    def on_attempt(failure: str | None) -> None:
        app.state.metrics.model_call(failure)
        app.state.alert.record(failure is None)
    return on_attempt


def get_settings() -> ApiSettings:
    return SETTINGS


def get_redis(request: Request):
    """The one Redis client of the process; tests replace it with a fake."""
    return request.app.state.redis


def get_agent(request: Request) -> Agent:
    """The one agent of the process; tests replace it with dependency_overrides."""
    return request.app.state.agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    """One agent (and so one async model client) for the whole process. The search models are loaded before the
    first request, not inside it."""
    env = find_env()
    if env:
        load_dotenv(env)
    if not api_keys():
        log.warning("API_KEYS is empty: every request will be refused (see .env.example)")
    agent = await asyncio.to_thread(Agent.from_config)      # starts the MCP server: blocking
    await asyncio.to_thread(agent.prepare)
    watch(app, agent.llm)
    app.state.agent = agent
    app.state.redis = aioredis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                                              decode_responses=True, socket_connect_timeout=2, socket_timeout=5)
    try:
        interrupted = await jobs.mark_interrupted(app.state.redis, SETTINGS.job_ttl_s)
        if interrupted:
            log.warning("%d unfinished job(s) of the previous run marked as interrupted", interrupted)
    except RedisError as e:
        log.warning("Redis is not reachable (%s): questions will get 503 until it is", e)
    yield
    await agent.llm.close()
    await app.state.redis.aclose()


app = FastAPI(title="The Link archive agent", lifespan=lifespan)
app.state.actions = PendingActions()
app.state.metrics = Metrics()
app.state.alert = ModelFailureAlert(ROOT / "output" / "alerts.jsonl", **load_config().get("alerts", {}))
app.add_middleware(Observer)


@app.exception_handler(RedisError)
async def redis_is_down(request: Request, error: RedisError):
    """Without Redis the limits cannot be checked, so no money is spent: a clear 503, not a 500."""
    log.error("Redis failed: %s", error)
    return JSONResponse(status_code=503, headers={"Retry-After": "10"},
                        content={"detail": "The service cannot check its limits right now. Please try again later."})


def trace_id_of(request) -> str | None:
    """The id Observer gave to this request: the trace of the agent carries the same one."""
    return getattr(getattr(request, "state", None), "trace_id", None)


@app.get("/metrics")
async def metrics_page(request: Request, caller: Caller = Depends(current_caller), redis=Depends(get_redis)):
    metrics: Metrics = request.app.state.metrics
    try:
        metrics.jobs_unfinished.set(await redis.scard(jobs.UNFINISHED))
    except RedisError:
        metrics.jobs_unfinished.set(float("nan"))       # unknown is not zero; the other numbers are still useful
    return Response(metrics.exposition(), media_type="text/plain; version=0.0.4")


# ---------------------------------------------------------------- one question

@dataclass(frozen=True)
class Admission:
    """A request that may be answered: from the cache (`hit`), or by the agent with money set aside for it."""
    caller: Caller
    redis: object
    settings: ApiSettings
    cache_key: str
    hit: dict | None = None
    counter: str | None = None          # the day's budget counter the reservation is in
    reserved: float = 0.0


async def admit(body: AskRequest, request: Request, caller: Caller = Depends(current_caller),
                agent: Agent = Depends(get_agent), redis=Depends(get_redis),
                settings: ApiSettings = Depends(get_settings)) -> Admission:
    """Runs before the endpoint, so a refusal is a plain 429 also for the stream and the background job."""
    metrics: Metrics = request.app.state.metrics
    wait = await quota.take_request(redis, caller.key_id, settings.requests_per_minute)
    if wait is not None:
        metrics.refused.labels("rate_limit").inc()
        raise HTTPException(status_code=429, headers={"Retry-After": str(wait)},
                            detail=f"More than {settings.requests_per_minute} requests in a minute")
    key = cache.key_of(agent, caller.user, body.question)
    hit = await cache.get(redis, key)
    metrics.cache.labels("hit" if hit else "miss").inc()
    if hit:
        return Admission(caller, redis, settings, key, hit=hit)       # a cached answer costs no money
    reserved = agent.limits.max_usd
    counter = await quota.reserve(redis, caller.key_id, reserved, settings.daily_usd_per_key)
    if counter is None:
        metrics.refused.labels("budget").inc()
        raise HTTPException(status_code=429, headers={"Retry-After": str(quota.seconds_to_next_day())},
                            detail="The daily budget of this key is used up")
    return Admission(caller, redis, settings, key, counter=counter, reserved=reserved)


async def run_turn(app: FastAPI, agent: Agent, user: str, question: str, on_event=None,
                   trace_id: str | None = None) -> dict:
    session = Session()
    trace = await agent.aturn(user, question, session, on_event, trace_id)
    app.state.metrics.turn(trace)
    if session.pending:
        app.state.actions.put(session.pending)
    await asyncio.to_thread(save_trace, trace)
    return trace


async def answer(app: FastAPI, agent: Agent, admission: Admission, question: str, on_event=None,
                 trace_id: str | None = None) -> AskResponse:
    """The answer of an admitted request. If the turn is cancelled or breaks, the reserved money stays counted:
    what was really spent is unknown, and the budget must not be refunded on a guess."""
    if admission.hit:
        response = AskResponse(trace_id=trace_id or uuid.uuid4().hex, cached=True,
                               usage=Usage(tokens_in=0, tokens_out=0, usd=0.0, seconds=0.0), **admission.hit)
        await asyncio.to_thread(save_trace, {
            "trace_id": response.trace_id, "user": admission.caller.user, "question": mask(question)[0], "cached": True,
            "answer": response.answer, "sources": response.sources, "stop": response.stop, "usd": 0.0,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        return response
    trace = await run_turn(app, agent, admission.caller.user, question, on_event, trace_id)
    response = response_of(trace)
    try:
        await quota.settle(admission.redis, admission.counter, admission.reserved, trace["usd"])
        used = float(await admission.redis.get(admission.counter))
        app.state.metrics.budget_used.labels(admission.caller.user).set(used / admission.settings.daily_usd_per_key)
        if cache.cacheable(trace):
            await cache.put(admission.redis, admission.cache_key,
                            response.model_dump(include={"answer", "sources", "partial", "stop"}),
                            admission.settings.cache_ttl_s)
    except RedisError as e:             # the answer is already paid for: give it to the user
        log.error("Redis failed after an answer: %s", e)
    if trace["stop"].startswith("llm_error") and not trace["sources"]:
        # no model answered and there is nothing to show: say when to come back, not "200 OK" and not 500
        raise HTTPException(status_code=503, headers={"Retry-After": str(RETRY_AFTER_S)}, detail=MODEL_DOWN)
    return response


def response_of(trace: dict) -> AskResponse:
    pending = trace.get("pending_action")
    return AskResponse(
        trace_id=trace["trace_id"], answer=trace["answer"] or "", sources=trace["sources"],
        partial=trace["partial"], stop=trace["stop"], fallback=trace.get("fallback", False),
        usage=Usage(tokens_in=trace["tokens_in"], tokens_out=trace["tokens_out"], usd=trace["usd"],
                    seconds=trace["seconds"]),
        pending_action=PendingAction(id=pending["id"], tool=pending["tool"], summary=pending["summary"])
        if pending else None)


@app.get("/health")
def health(agent: Agent = Depends(get_agent)):
    return {"status": "ok", "model": agent.info.get("model")}


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest, request: Request, admission: Admission = Depends(admit),
              agent: Agent = Depends(get_agent)):
    return await answer(request.app, agent, admission, body.question, trace_id=trace_id_of(request))


@app.post("/ask/stream", response_class=EventSourceResponse)
async def ask_stream(body: AskRequest, request: Request, admission: Admission = Depends(admit),
                     agent: Agent = Depends(get_agent)):
    """The same as /ask as server-sent events: "step" after every tool call, "token" for pieces of the answer,
    "reset" (drop the text received so far), then "done" with the body of /ask, or "error".

    The text is streamed as the model writes it only when the critic cannot rewrite it; otherwise it arrives after
    the check, in one piece. In both cases the tokens since the last "reset" add up to done.answer."""
    events: asyncio.Queue = asyncio.Queue()

    async def on_event(name: str, data: dict) -> None:
        events.put_nowait((name, data))

    async def work() -> AskResponse:
        try:
            return await answer(request.app, agent, admission, body.question, on_event, trace_id_of(request))
        finally:
            events.put_nowait(None)         # the end of the events, also after a failure

    task = asyncio.create_task(work())
    shown = ""                              # the text the reader has now
    try:
        while (item := await events.get()) is not None:
            name, data = item
            if name == "token":
                shown += data["text"]
            elif name == "reset":
                shown = ""
            yield ServerSentEvent(event=name, data=data)
        response = await task
        # what was not streamed: a checked or cached answer, a mark added after the last token, or a fallback text
        if not response.answer.startswith(shown):
            shown = ""
            yield ServerSentEvent(event="reset", data={})
        if response.answer[len(shown):]:
            yield ServerSentEvent(event="token", data={"text": response.answer[len(shown):]})
        yield ServerSentEvent(event="done", data=response.model_dump())
    except HTTPException as e:              # the status 200 is already sent: the 503 becomes an event
        yield ServerSentEvent(event="error", data={"message": e.detail, "retry_after": RETRY_AFTER_S})
    except Exception:                       # noqa: BLE001 - the status 200 is already sent: say it as an event
        log.exception("the stream failed")
        yield ServerSentEvent(event="error", data={"message": "The request failed. Please try again."})
    finally:
        if not task.done():                 # the reader left: stop the model call, it costs money
            task.cancel()
            log.info("the client left the stream; the turn was cancelled")


# ---------------------------------------------------------------- long questions in the background

async def run_job(app: FastAPI, agent: Agent, admission: Admission, question: str, job_id: str,
                  trace_id: str | None = None) -> None:
    ttl = admission.settings.job_ttl_s
    try:
        await jobs.update(admission.redis, job_id, ttl, status="running")
        response = await answer(app, agent, admission, question, trace_id=trace_id)
        failed = response.stop.startswith("llm_error")
        await jobs.update(admission.redis, job_id, ttl, status="failed" if failed else "done",
                          result=response.model_dump(), error="The model was unavailable." if failed else None)
    except HTTPException as e:
        await jobs.update(admission.redis, job_id, ttl, status="failed", error=e.detail)
    except Exception:                   # noqa: BLE001 - nobody waits for this call: the status is the only report
        log.exception("job %s failed", job_id)
        await jobs.update(admission.redis, job_id, ttl, status="failed", error="The job failed. Please try again.")


@app.post("/jobs", status_code=202, response_model=JobAccepted)
async def create_job(body: AskRequest, request: Request, background: BackgroundTasks,
                     admission: Admission = Depends(admit), agent: Agent = Depends(get_agent)):
    job_id = await jobs.create(admission.redis, admission.caller.user, admission.settings.job_ttl_s)
    background.add_task(run_job, request.app, agent, admission, body.question, job_id, trace_id_of(request))
    return JobAccepted(job_id=job_id, status="queued")


@app.get("/jobs/{job_id}", response_model=JobStatus)
async def job_status(job_id: str, caller: Caller = Depends(current_caller), redis=Depends(get_redis)):
    """Asking for the status is not counted against the limit: a client is meant to ask until the job is done."""
    job = await jobs.get(redis, job_id)
    if job is None or job["user"] != caller.user:
        raise HTTPException(status_code=404, detail="There is no job with this id")
    return JobStatus(**{k: job[k] for k in ("job_id", "status", "result", "error")})


# ---------------------------------------------------------------- the confirmation of an action

@app.post("/actions/{action_id}/confirm", response_model=ConfirmResponse)
async def confirm(action_id: str, body: ConfirmRequest, request: Request, caller: Caller = Depends(current_caller),
                  agent: Agent = Depends(get_agent)):
    actions: PendingActions = request.app.state.actions
    user = caller.user
    pending = actions.take(user, action_id)         # taken before any await: two requests cannot both run it
    if pending is None:
        raise HTTPException(status_code=404, detail="There is no action with this id waiting for your confirmation")
    session = Session(pending=pending)
    outcome = await asyncio.to_thread(agent.confirm, user, session, body.approve)
    if session.pending:                             # the write could not be confirmed: it may be confirmed again
        actions.put(session.pending)
        raise HTTPException(status_code=503, detail=outcome["message"], headers={"Retry-After": "5"})
    return ConfirmResponse(status=outcome["status"], message=outcome["message"])
