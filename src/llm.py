"""Client of the agent's model: one OpenAI-compatible interface (OpenRouter), settings from config.toml.

One call = the messages and the tool specs in, the model's message out (text and/or tool calls), with the tokens,
the price and the time. Timeouts, connection errors, 429 and 5xx of the model are retried with exponential backoff;
other errors (bad request, wrong key, unknown model) fail at once.

The client is asynchronous: while one request waits for the model, the server answers the others.
FallbackLLM puts a spare model behind the main one for the time the main one is down.
"""

import asyncio
import logging
import os
import time
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import httpx
import openai
from dotenv import load_dotenv
from openai import AsyncOpenAI

from faults import FaultInjector

log = logging.getLogger("uvicorn.error")

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.toml"

RETRYABLE = (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)


class StreamBroken(RuntimeError):
    """The stream of the model ended before the reply did."""


# the model cannot be used right now: worth asking another one. A bad request or a wrong key is not among them.
UNAVAILABLE_MODEL = (*RETRYABLE, StreamBroken)


def simulated_failure(kind: str) -> Exception:
    """The error the SDK raises in that situation, for FAULTS=llm:..."""
    request = httpx.Request("POST", "http://simulated")
    if kind == "timeout":
        return openai.APITimeoutError(request=request)
    error, status = (openai.RateLimitError, 429) if kind == "429" else (openai.InternalServerError, 503)
    return error(f"simulated: {status}", response=httpx.Response(status, request=request), body=None)


def failure_kind(error: Exception) -> str:
    """A short name of a failed attempt, for the metrics."""
    kinds = ((openai.RateLimitError, "rate_limit_429"), (openai.APITimeoutError, "timeout"),
             (openai.APIConnectionError, "connection"), (openai.InternalServerError, "server_5xx"))
    return next((name for kind, name in kinds if isinstance(error, kind)), "other")


@dataclass(frozen=True)
class LLMConfig:
    model: str
    base_url: str
    api_key_env: str | None = None
    temperature: float | None = None
    max_tokens: int = 800
    timeout_s: float = 30.0
    max_retries: int = 2
    price_in_per_1m: float = 0.0
    price_out_per_1m: float = 0.0
    extra_body: dict | None = None      # parameters of the provider that the SDK does not know


def load_config(path: Path = CONFIG_PATH) -> dict:
    """The whole config.toml as a dict; [llm] becomes an LLMConfig."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    data["llm"] = LLMConfig(**data["llm"])
    if "llm_fallback" in data:
        data["llm_fallback"] = LLMConfig(**data["llm_fallback"])
    return data


def find_env() -> Path | None:
    """The .env of the repository, or None. Only this one: a .env outside the repository would be a hidden
    dependency on the folders around it."""
    env = ROOT / ".env"
    return env if env.exists() else None


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str          # raw JSON text, as the model wrote it: validated by the agent, not here


@dataclass(frozen=True)
class Reply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    attempts: int = 1
    fallback: bool = False      # True: the spare model answered
    billed_usd: float | None = None     # the charge the provider reports with the usage (OpenRouter: usage.cost)
    cached_tokens: int = 0      # input tokens the provider took from its prompt cache

    def as_message(self) -> dict:
        """The reply as an assistant message for the history of the conversation."""
        message: dict = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [{"id": c.id, "type": "function",
                                      "function": {"name": c.name, "arguments": c.arguments}} for c in self.tool_calls]
        return message


class LLMClient:
    def __init__(self, config: LLMConfig, faults: FaultInjector | None = None, name: str = "llm"):
        self.config = config
        self.faults = faults or FaultInjector()     # FAULTS=<name>:503 makes this model fail on purpose
        self.name = name
        self.on_attempt = None          # on_attempt(failure kind or None): the server counts attempts and failures
        key = "not-needed"
        if config.api_key_env:
            env = find_env()
            if env:
                load_dotenv(env)
            key = os.getenv(config.api_key_env)
            if not key:
                raise SystemExit(f"{config.api_key_env} is missing: copy .env.example to .env and set it")
        # max_retries=0: the retries are ours, so that every attempt is counted in Reply.attempts
        self._client = AsyncOpenAI(base_url=config.base_url, api_key=key, timeout=config.timeout_s, max_retries=0)

    async def chat(self, messages: list[dict], tools: list[dict] | None = None, on_token=None) -> Reply:
        """One reply of the model. With `on_token` (an async function) the reply is streamed and every piece of its
        text is handed over as it arrives; the returned Reply is the same as without streaming."""
        c = self.config
        extra = {} if c.temperature is None else {"temperature": c.temperature}
        if tools:
            extra["tools"] = tools
        start = time.perf_counter()
        sent = False                    # once the reader has seen text, a retry would repeat it

        async def forward(piece: str) -> None:
            nonlocal sent
            sent = True
            await on_token(piece)

        if c.extra_body:
            extra["extra_body"] = c.extra_body
        request = {"model": c.model, "messages": messages, "max_tokens": c.max_tokens, **extra}
        for attempt in range(1, c.max_retries + 2):
            try:
                simulated = self.faults.take(self.name, ("timeout", "503", "429"))
                if simulated:
                    raise simulated_failure(simulated)
                if on_token is None:
                    content, calls, finish, usage = await self._complete(request)
                else:
                    content, calls, finish, usage = await self._stream(request, forward)
            except RETRYABLE as e:
                self._report(failure_kind(e))
                if attempt > c.max_retries or sent:
                    raise
                await asyncio.sleep(2 ** (attempt - 1))         # 1 s, 2 s, ...
                continue
            except Exception as e:                              # a wrong key, a broken stream: not retried
                self._report(failure_kind(e))
                raise
            self._report(None)
            tokens_in = usage.prompt_tokens if usage else 0
            tokens_out = usage.completion_tokens if usage else 0
            return Reply(content=content, tool_calls=calls, finish_reason=finish,
                         input_tokens=tokens_in, output_tokens=tokens_out, billed_usd=getattr(usage, "cost", None),
                         cached_tokens=getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0,
                         cost_usd=(tokens_in * c.price_in_per_1m + tokens_out * c.price_out_per_1m) / 1_000_000,
                         latency_s=time.perf_counter() - start, attempts=attempt)
        raise AssertionError("unreachable")

    def _report(self, failure: str | None) -> None:
        if self.on_attempt:
            self.on_attempt(failure)

    async def _complete(self, request: dict):
        """(text, tool calls, finish reason, usage) of a reply received in one piece."""
        r = await self._client.chat.completions.create(**request)
        message = r.choices[0].message
        calls = [ToolCall(id=t.id, name=t.function.name, arguments=t.function.arguments or "")
                 for t in (message.tool_calls or [])]
        return message.content or "", calls, r.choices[0].finish_reason, r.usage

    async def _stream(self, request: dict, on_token):
        """The same from a stream. A tool call arrives in pieces that carry its index; the usage comes in a last
        chunk without choices. Leaving the `async with` closes the connection, also when the request is cancelled."""
        stream = await self._client.chat.completions.create(**request, stream=True,
                                                            stream_options={"include_usage": True})
        content, calls, finish, usage = [], {}, None, None
        async with stream:
            async for chunk in stream:
                usage = chunk.usage or usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta.content:
                    content.append(choice.delta.content)
                    await on_token(choice.delta.content)
                for part in choice.delta.tool_calls or []:
                    call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                    call["id"] = part.id or call["id"]
                    if part.function:
                        call["name"] = part.function.name or call["name"]
                        call["arguments"] += part.function.arguments or ""
                finish = choice.finish_reason or finish
        if finish in (None, "error"):
            raise StreamBroken(f"the stream of the model broke off (finish_reason={finish})")
        return "".join(content), [ToolCall(**calls[i]) for i in sorted(calls)], finish, usage

    async def close(self) -> None:
        """Close the HTTP connections (the server calls it on shutdown)."""
        await self._client.close()


class FallbackLLM:
    """The model of the agent with a spare one behind it; chat() as in LLMClient.

    When the main model is unavailable, the same request goes to the spare one. For `cooldown_s` seconds after that
    the spare one is asked first, so that an outage is not waited for again in every step; if the spare one fails
    too, the main one is still tried."""

    def __init__(self, primary: LLMClient, fallback: LLMClient, cooldown_s: float = 30.0, clock=time.monotonic):
        self.primary = primary
        self.fallback = fallback
        self.config = primary.config        # limits and versions are those of the main model
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._skip_until = 0.0

    async def chat(self, messages: list[dict], tools: list[dict] | None = None, on_token=None) -> Reply:
        shown = False                       # the reader has seen text: another model cannot continue it

        async def forward(piece: str) -> None:
            nonlocal shown
            shown = True
            await on_token(piece)

        order = [self.primary, self.fallback]
        if self.clock() < self._skip_until:
            order.reverse()
        for client in order:
            try:
                reply = await client.chat(messages, tools, on_token=forward if on_token else None)
            except UNAVAILABLE_MODEL as error:
                if client is self.primary:
                    self._skip_until = self.clock() + self.cooldown_s
                if shown or client is order[-1]:
                    raise
                log.warning("the model %s is unavailable (%s): asking the other one", client.config.model,
                            type(error).__name__)
                continue
            if client is self.primary:
                self._skip_until = 0.0
            return replace(reply, fallback=client is self.fallback)
        raise AssertionError("unreachable")

    async def close(self) -> None:
        await self.primary.close()
        await self.fallback.close()


def build_model(config: dict, faults: FaultInjector | None = None):
    """The model of config.toml: [llm], with [llm_fallback] behind it when there is one."""
    primary = LLMClient(config["llm"], faults, "llm")
    if "llm_fallback" not in config:
        return primary
    return FallbackLLM(primary, LLMClient(config["llm_fallback"], faults, "llm_fallback"))


def describe(config: LLMConfig) -> str:
    """One line for the console before a paid run: which model, where, with which key variable."""
    return f"model {config.model} | {config.base_url} | key from {config.api_key_env}"
