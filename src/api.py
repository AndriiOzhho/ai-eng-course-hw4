"""The HTTP API of the agent.

    python -m uvicorn api:app --app-dir src          # documentation of the endpoints: http://127.0.0.1:8000/docs

Every request carries X-API-Key. API_KEYS in .env names the user of every key ("key1:researcher,key2:archivist");
the access groups of a user come from config.toml, never from the request. One request is one question: the API
keeps no conversation.
"""

import asyncio
import logging
import os
import secrets
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent

from agent import Agent, Session, save_trace
from llm import find_env
from schemas import AskRequest, AskResponse, ConfirmRequest, ConfirmResponse, PendingAction, Usage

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


def current_user(x_api_key: str = Header(default="")) -> str:
    for key, user in api_keys().items():
        if secrets.compare_digest(key.encode(), x_api_key.encode()):
            return user
    raise HTTPException(status_code=401, detail="Unknown or missing X-API-Key")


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
    app.state.agent = agent
    yield
    await agent.llm.close()


app = FastAPI(title="The Link archive agent", lifespan=lifespan)
app.state.actions = PendingActions()


# ---------------------------------------------------------------- one question

async def run_turn(app: FastAPI, agent: Agent, user: str, question: str, on_event=None) -> dict:
    session = Session()
    trace = await agent.aturn(user, question, session, on_event)
    if session.pending:
        app.state.actions.put(session.pending)
    await asyncio.to_thread(save_trace, trace)
    return trace


def response_of(trace: dict) -> AskResponse:
    pending = trace.get("pending_action")
    return AskResponse(
        trace_id=trace["trace_id"], answer=trace["answer"] or "", sources=trace["sources"],
        partial=trace["partial"], stop=trace["stop"],
        usage=Usage(tokens_in=trace["tokens_in"], tokens_out=trace["tokens_out"], usd=trace["usd"],
                    seconds=trace["seconds"]),
        pending_action=PendingAction(id=pending["id"], tool=pending["tool"], summary=pending["summary"])
        if pending else None)


@app.get("/health")
def health(agent: Agent = Depends(get_agent)):
    return {"status": "ok", "model": agent.info.get("model")}


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest, request: Request, user: str = Depends(current_user),
              agent: Agent = Depends(get_agent)):
    return response_of(await run_turn(request.app, agent, user, body.question))


@app.post("/ask/stream", response_class=EventSourceResponse)
async def ask_stream(body: AskRequest, request: Request, user: str = Depends(current_user),
                     agent: Agent = Depends(get_agent)):
    """The same as /ask as server-sent events: "step" after every tool call, "token" for pieces of the answer,
    "reset" (drop the text received so far), then "done" with the body of /ask, or "error".

    The text is streamed as the model writes it only when the critic cannot rewrite it; otherwise it arrives after
    the check, in one piece. In both cases the tokens since the last "reset" add up to done.answer."""
    events: asyncio.Queue = asyncio.Queue()

    async def on_event(name: str, data: dict) -> None:
        events.put_nowait((name, data))

    async def work() -> dict:
        try:
            return await run_turn(request.app, agent, user, body.question, on_event)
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
        response = response_of(await task)
        # what was not streamed: a checked answer, a mark added after the last token, or a fallback text
        if not response.answer.startswith(shown):
            shown = ""
            yield ServerSentEvent(event="reset", data={})
        if response.answer[len(shown):]:
            yield ServerSentEvent(event="token", data={"text": response.answer[len(shown):]})
        yield ServerSentEvent(event="done", data=response.model_dump())
    except Exception:                       # noqa: BLE001 - the status 200 is already sent: say it as an event
        log.exception("the stream failed")
        yield ServerSentEvent(event="error", data={"message": "The request failed. Please try again."})
    finally:
        if not task.done():                 # the reader left: stop the model call, it costs money
            task.cancel()
            log.info("the client left the stream; the turn was cancelled")


# ---------------------------------------------------------------- the confirmation of an action

@app.post("/actions/{action_id}/confirm", response_model=ConfirmResponse)
async def confirm(action_id: str, body: ConfirmRequest, request: Request, user: str = Depends(current_user),
                  agent: Agent = Depends(get_agent)):
    actions: PendingActions = request.app.state.actions
    pending = actions.take(user, action_id)         # taken before any await: two requests cannot both run it
    if pending is None:
        raise HTTPException(status_code=404, detail="There is no action with this id waiting for your confirmation")
    session = Session(pending=pending)
    outcome = await asyncio.to_thread(agent.confirm, user, session, body.approve)
    if session.pending:                             # the write could not be confirmed: it may be confirmed again
        actions.put(session.pending)
        raise HTTPException(status_code=503, detail=outcome["message"], headers={"Retry-After": "5"})
    return ConfirmResponse(status=outcome["status"], message=outcome["message"])
