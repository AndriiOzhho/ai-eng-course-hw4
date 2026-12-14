"""The host's side of MCP: start the "link-ads" server, list its tools, call them from the synchronous agent.

    pool = McpPool(SERVER, log=ROOT / "output" / "logs" / "ads_server.log")
    specs = pool.specs(["public"])                 # tools/list -> function specs for the model
    tools = pool.tools(["public"], faults)         # name -> McpTool, used by the agent like a local tool

The agent knows nothing about the ads: the names, descriptions and argument schemas of the tools come from the server.
The access groups of a user are fixed when the host starts the server (ADS_GROUPS): one server per set of groups.
The MCP client is asynchronous and the agent is not, so every server runs in its own event loop in a background thread.
"""

import asyncio
import atexit
import concurrent.futures
import json
import os
import sys
import threading
from pathlib import Path

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel

from faults import FaultInjector, ServiceUnavailable
from tools import ToolRefused, ToolResult, validated

SERVER = Path(__file__).resolve().parent / "ads_server.py"

# The code word at the start of a server error -> the kind of the error in the trace. Refusals are answers, not
# failures: they are never retried.
ERROR_KINDS = {"not_found": "not_found", "no_analysis": "no_analysis", "access_denied": "denied"}


# ---------------------------------------------------------------- one server

class McpConnection:
    """One server subprocess for one set of access groups, open until close()."""

    def __init__(self, script: Path, groups: list[str], log: Path | None = None, start_timeout: float = 30.0):
        self.groups = tuple(groups)
        env = {**os.environ, "ADS_GROUPS": ",".join(self.groups)}
        self.params = StdioServerParameters(command=sys.executable, args=[str(script)], env=env)
        self.log = log
        self.tools: list = []
        self._client = None
        self._closing: asyncio.Event | None = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._ready: concurrent.futures.Future = concurrent.futures.Future()
        self._served = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        try:
            self._ready.result(start_timeout)
        except Exception:
            self.close()
            raise

    async def _serve(self) -> None:
        # The client is opened and closed in this one task: its task groups must not cross tasks.
        self._closing = asyncio.Event()
        errlog = None
        try:
            if self.log:
                self.log.parent.mkdir(parents=True, exist_ok=True)
                errlog = self.log.open("a", encoding="utf-8")       # server logs go to a file, not the console
            transport = stdio_client(self.params, errlog=errlog) if errlog else stdio_client(self.params)
            async with Client(transport) as client:
                self._client = client
                self.tools = (await client.list_tools()).tools
                self._ready.set_result(True)
                await self._closing.wait()
        except BaseException as e:      # noqa: BLE001 - reported to the waiting constructor
            if not self._ready.done():
                self._ready.set_exception(e)
        finally:
            if errlog:
                errlog.close()

    def call(self, name: str, args: dict, timeout: float) -> tuple[str, bool]:
        """(text, is_error) of one tools/call. A server that does not answer in time raises TimeoutError; a broken
        connection raises ServiceUnavailable (both may be retried)."""
        if self._client is None:
            raise ServiceUnavailable("the MCP server is not running")
        future = asyncio.run_coroutine_threadsafe(
            self._client.call_tool(name, args, read_timeout_seconds=timeout), self._loop)
        try:
            result = future.result(timeout + 1)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"the MCP server gave no answer in {timeout:g} s") from None
        except Exception as e:          # noqa: BLE001 - the transport failed: the server is gone or broken
            if "timed out" in str(e).lower():
                raise TimeoutError(f"the MCP server gave no answer in {timeout:g} s") from None
            raise ServiceUnavailable(f"the MCP server did not answer ({type(e).__name__}: {e})") from None
        text = "\n".join(item.text for item in result.content if item.type == "text")
        return text, bool(result.is_error)

    def close(self) -> None:
        if self._closing is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._closing.set)
            try:
                self._served.result(10)
            except Exception:           # noqa: BLE001 - closing anyway
                pass
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)


class McpPool:
    """Servers by access groups, started on first use and closed at exit."""

    def __init__(self, script: Path = SERVER, log: Path | None = None):
        self.script = script
        self.log = log
        self.connections: dict[tuple, McpConnection] = {}
        self._lock = threading.Lock()
        atexit.register(self.close)

    def connection(self, groups) -> McpConnection:
        key = tuple(sorted(groups))
        with self._lock:
            if key not in self.connections:
                self.connections[key] = McpConnection(self.script, list(key), self.log)
            return self.connections[key]

    def specs(self, groups) -> list[dict]:
        return [mcp_spec(tool) for tool in self.connection(groups).tools]

    def tools(self, groups, faults: FaultInjector | None = None) -> dict:
        return {tool.name: McpTool(tool.name, self, groups, tool.input_schema, faults)
                for tool in self.connection(groups).tools}

    def close(self) -> None:
        for connection in self.connections.values():
            connection.close()
        self.connections.clear()


def mcp_spec(tool) -> dict:
    """An MCP tool from tools/list -> a function spec for the chat API, with the server's schema as it is."""
    schema = json.loads(json.dumps(tool.input_schema))
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    return {"type": "function",
            "function": {"name": tool.name, "description": tool.description or "", "parameters": schema}}


# ---------------------------------------------------------------- the answers of the server

class AdHit(BaseModel):
    ad_id: str
    issue: str
    text: str
    score: float


class SearchAdsResponse(BaseModel):
    hits: list[AdHit]


class Ad(BaseModel):
    ad_id: str
    issue: str
    text: str
    has_analysis: bool


class Analysis(BaseModel):
    model_config = {"extra": "allow"}       # the fields of the analysis are the server's business
    ad_id: str


def format_search(data: SearchAdsResponse, args: dict) -> ToolResult:
    if not data.hits:
        return ToolResult(f"No ads found for '{args.get('query', '')}'. Try other English words once; if nothing "
                          "comes back again, no ad in the collection mentions it.")
    lines = [f"[{h.ad_id}] The Link, issue {h.issue}: {h.text}" for h in data.hits]
    return ToolResult("\n\n".join(lines), [h.ad_id for h in data.hits])


def format_ad(data: Ad, args: dict) -> ToolResult:
    analysis = ("a structured analysis exists (restricted: get_ad_analysis)" if data.has_analysis
                else "no structured analysis exists for this ad")
    return ToolResult(f"[{data.ad_id}] The Link, issue {data.issue}: {data.text}\n({analysis})", [data.ad_id])


def format_analysis(data: Analysis, args: dict) -> ToolResult:
    body = json.dumps(data.model_dump(), ensure_ascii=False, indent=1)
    return ToolResult(f"[{data.ad_id}] structured analysis (restricted, made by hand in HW1):\n{body}", [data.ad_id])


# tool name -> (response schema, formatter); a tool the host does not know yet is passed through as plain text
FORMATS = {"search_ads": (SearchAdsResponse, format_search),
           "get_ad": (Ad, format_ad),
           "get_ad_analysis": (Analysis, format_analysis)}


# ---------------------------------------------------------------- one tool for the agent

class McpTool:
    """A tool of the MCP server as the agent sees it: the same three layers as a local tool (fetch, validate,
    format) and the same faults. Read-only: the server has no tool with a side effect."""

    read_only = True

    def __init__(self, name: str, pool: McpPool, groups, schema: dict, faults: FaultInjector | None = None,
                 timeout: float = 10.0):
        self.name = name
        self.pool = pool
        self.groups = tuple(groups)
        self.schema = schema
        self.faults = faults or FaultInjector()
        self.timeout = timeout

    def bind(self, groups) -> "McpTool":
        """The same tool for another user's access groups (another server process)."""
        return McpTool(self.name, self.pool, groups, self.schema, self.faults, self.timeout)

    def prepare(self) -> None:
        self.pool.connection(self.groups)       # starting a server is not part of the timeout of a call

    def check_args(self, parsed) -> tuple[dict | None, str | None]:
        """Only what the host can check without the server: a JSON object without unknown arguments (the server
        would silently drop them). The values are validated by the server against its own schema."""
        if not isinstance(parsed, dict):
            return None, "ERROR: arguments must be a JSON object"
        allowed = list(self.schema.get("properties", {}))
        unknown = [k for k in parsed if k not in allowed]
        if unknown:
            return None, f"ERROR: unknown argument(s) {', '.join(unknown)}; the only arguments are {', '.join(allowed)}"
        return parsed, None

    def fetch(self, args: dict) -> dict:
        text, is_error = self.pool.connection(self.groups).call(self.name, args, self.timeout)
        if is_error:
            raise refusal(text)
        try:
            return json.loads(text)
        except ValueError:
            return {"text": text}

    def __call__(self, args: dict) -> ToolResult:
        raw = self.faults.call(self.name, self.fetch, args)
        if self.name not in FORMATS:
            return ToolResult(raw.get("text", json.dumps(raw, ensure_ascii=False)))
        model, formatter = FORMATS[self.name]
        return formatter(validated(model, raw, self.name), args)


def refusal(text: str) -> ToolRefused:
    """A server error -> ToolRefused with its kind: a refusal (no access, not found) or bad arguments."""
    message = text.split(": ", 1)[1] if text.startswith("Error executing tool") else text
    code = message.split(":", 1)[0].strip()
    if code in ERROR_KINDS:
        return ToolRefused(message, ERROR_KINDS[code])
    if "validation error" in message:
        # pydantic's text without the link to its docs: what the model needs to fix the call
        lines = [line for line in message.splitlines() if "errors.pydantic.dev" not in line]
        return ToolRefused("\n".join(lines).strip(), "bad_arguments")
    return ToolRefused(message, "failed")
