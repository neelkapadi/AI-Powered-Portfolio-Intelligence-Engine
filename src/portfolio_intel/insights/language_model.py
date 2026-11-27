"""A minimal client for Groq's chat completions endpoint.

Groq's free tier serves open models through an OpenAI-compatible endpoint, so
one JSON POST with ``requests`` is enough; no SDK is needed. The key is read
from the ``GROQ_API_KEY`` environment variable by the caller and is never
logged or included in error messages.

Free-tier limits are tight (for example 8,000 tokens a minute), so a rate
limit is waited out up to four times, honouring Groq's ``retry-after`` header.
``chat`` supports tool calling for the Part 8 agent.
"""

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

import requests

logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
API_KEY_VARIABLE = "GROQ_API_KEY"
MODEL_VARIABLE = "GROQ_MODEL"
REQUEST_TIMEOUT_SECONDS = 60.0
# Rate limits on the free tier can persist for several seconds.
MAX_ATTEMPTS = 5
# Free-tier limits reset each minute, so a wait of up to a minute can succeed.
MAX_WAIT_SECONDS = 60.0
# Low temperature keeps summaries close to the facts they are given.
TEMPERATURE = 0.2
TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class LanguageModelError(RuntimeError):
    """The language model could not produce an answer."""


class LanguageModel(Protocol):
    """Anything that turns a system prompt and a user message into text."""

    def complete(self, *, system: str, user: str) -> str: ...


class ChatModel(Protocol):
    """A model that can hold a conversation and request tool calls."""

    def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]],
    ) -> "ChatReply": ...


class PostResponse(Protocol):
    """The parts of an HTTP response the client reads."""

    @property
    def status_code(self) -> int: ...

    @property
    def headers(self) -> Mapping[str, str]: ...

    def json(self) -> object: ...


class HttpPoster(Protocol):
    """An HTTP client that can send a JSON POST (``requests.Session`` qualifies)."""

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        json: object,
        timeout: float,
    ) -> PostResponse: ...


def retry_delay_seconds(response: PostResponse, *, attempt: int) -> float:
    """Groq's suggested wait if it gives one, else 2, 4, 8... seconds; capped."""
    suggested = response.headers.get("retry-after")
    try:
        delay = float(suggested) if suggested is not None else 2.0**attempt
    except ValueError:
        delay = 2.0**attempt
    return min(max(delay, 0.0), MAX_WAIT_SECONDS)


def as_object(value: object) -> dict[str, object] | None:
    """``value`` as a JSON object with string keys, or None if it is not one."""
    if not isinstance(value, dict):
        return None
    return cast(dict[str, object], value)


def first_message(body: object) -> dict[str, object]:
    """The first choice's message from a chat completions response body.

    Raises:
        LanguageModelError: The body does not have the expected shape.
    """
    response = as_object(body)
    choices = response.get("choices") if response else None
    if not isinstance(choices, list) or not choices:
        raise LanguageModelError("Unexpected response: no choices")
    choice = as_object(cast(list[object], choices)[0])
    message = as_object(choice.get("message")) if choice else None
    if message is None:
        raise LanguageModelError("Unexpected response: no message")
    return message


def message_text(body: object) -> str:
    """The assistant's text from a chat completions response body.

    Raises:
        LanguageModelError: The body has no message text.
    """
    content = first_message(body).get("content")
    if not isinstance(content, str) or not content.strip():
        raise LanguageModelError("Unexpected response: no message text")
    return content.strip()


@dataclass(frozen=True)
class ToolCall:
    """A tool the model asked to run, with its arguments as a JSON string."""

    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatReply:
    """The model's text and any tool calls it requested in one turn."""

    content: str
    tool_calls: tuple[ToolCall, ...]
    total_tokens: int


def parse_tool_call(value: object) -> ToolCall:
    """One entry of a message's ``tool_calls``.

    Raises:
        LanguageModelError: The entry does not have the expected shape.
    """
    call = as_object(value)
    function = as_object(call.get("function")) if call else None
    call_id = call.get("id") if call else None
    name = function.get("name") if function else None
    arguments = function.get("arguments") if function else None
    if not (
        isinstance(call_id, str)
        and isinstance(name, str)
        and isinstance(arguments, str)
    ):
        raise LanguageModelError("Unexpected response: malformed tool call")
    return ToolCall(call_id=call_id, name=name, arguments=arguments)


def chat_reply(body: object) -> ChatReply:
    """Text, tool calls and token usage from a chat completions response body.

    Raises:
        LanguageModelError: The body has neither text nor tool calls.
    """
    message = first_message(body)
    content = message.get("content")
    text = content.strip() if isinstance(content, str) else ""
    raw_calls = message.get("tool_calls")
    calls = (
        tuple(parse_tool_call(call) for call in cast(list[object], raw_calls))
        if isinstance(raw_calls, list)
        else ()
    )
    if not text and not calls:
        raise LanguageModelError("Unexpected response: no text and no tool calls")

    response = as_object(body)
    usage = as_object(response.get("usage")) if response else None
    tokens = usage.get("total_tokens") if usage else None
    return ChatReply(
        content=text,
        tool_calls=calls,
        total_tokens=tokens if isinstance(tokens, int) else 0,
    )


@dataclass
class GroqClient:
    """Chat completions on Groq, with bounded retries for transient failures."""

    api_key: str = field(repr=False)
    session: HttpPoster
    model: str = DEFAULT_MODEL
    sleep: Callable[[float], None] = time.sleep

    def complete(self, *, system: str, user: str) -> str:
        """Send one system prompt and user message; return the reply text.

        Raises:
            LanguageModelError: Groq refused the request, stayed unavailable
                after the retries, or returned an unexpected body.
        """
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return message_text(self.send({"messages": messages}))

    def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]],
    ) -> ChatReply:
        """One turn of a conversation in which the model may call ``tools``.

        Raises:
            LanguageModelError: As for ``complete``.
        """
        return chat_reply(self.send({"messages": list(messages), "tools": list(tools)}))

    def send(self, request: Mapping[str, object]) -> object:
        """POST ``request`` (plus model and temperature) and return the JSON body.

        Raises:
            LanguageModelError: As for ``complete``.
        """
        payload = {"model": self.model, "temperature": TEMPERATURE, **request}
        headers = {"Authorization": f"Bearer {self.api_key}"}

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self.session.post(
                    GROQ_CHAT_URL,
                    headers=headers,
                    json=payload,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == MAX_ATTEMPTS:
                    raise LanguageModelError("Groq could not be reached") from exc
                self.sleep(2.0**attempt)
                continue

            if response.status_code == 200:
                return response.json()

            # Rate limits and server errors may pass; anything else will not.
            if response.status_code not in TRANSIENT_STATUS_CODES:
                raise LanguageModelError(
                    f"Groq rejected the request (HTTP {response.status_code})"
                )
            if attempt == MAX_ATTEMPTS:
                raise LanguageModelError(
                    f"Groq still unavailable after {MAX_ATTEMPTS} attempts "
                    f"(HTTP {response.status_code})"
                )
            delay = retry_delay_seconds(response, attempt=attempt)
            logger.info(
                "Groq returned HTTP %s; retrying in %.0f s", response.status_code, delay
            )
            self.sleep(delay)

        raise LanguageModelError("Groq request was not attempted")


def groq_client_from_environment(
    environment: Mapping[str, str], session: HttpPoster
) -> GroqClient | None:
    """A Groq client if ``GROQ_API_KEY`` is set, else None (summaries use the template)."""
    api_key = environment.get(API_KEY_VARIABLE, "").strip()
    if not api_key:
        return None
    model = environment.get(MODEL_VARIABLE, "").strip() or DEFAULT_MODEL
    return GroqClient(api_key=api_key, session=session, model=model)
