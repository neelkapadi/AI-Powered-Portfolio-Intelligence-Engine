"""A minimal client for Groq's chat completions endpoint.

Groq's free tier serves open models through an OpenAI-compatible endpoint, so
one JSON POST with ``requests`` is enough; no SDK is needed. The key is read
from the ``GROQ_API_KEY`` environment variable by the caller and is never
logged or included in error messages.

Free-tier limits are tight (for example 8,000 tokens a minute), so a rate
limit is waited out at most twice, honouring Groq's ``retry-after`` header.
"""

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

import requests

logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
API_KEY_VARIABLE = "GROQ_API_KEY"
MODEL_VARIABLE = "GROQ_MODEL"
REQUEST_TIMEOUT_SECONDS = 60.0
MAX_ATTEMPTS = 3
MAX_WAIT_SECONDS = 30.0
# Low temperature keeps summaries close to the facts they are given.
TEMPERATURE = 0.2
TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class LanguageModelError(RuntimeError):
    """The language model could not produce an answer."""


class LanguageModel(Protocol):
    """Anything that turns a system prompt and a user message into text."""

    def complete(self, *, system: str, user: str) -> str: ...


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


def message_text(body: object) -> str:
    """The assistant's text from a chat completions response body.

    Raises:
        LanguageModelError: The body does not have the expected shape.
    """
    if not isinstance(body, dict):
        raise LanguageModelError("Unexpected response: not a JSON object")
    choices = body.get("choices")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if not isinstance(choices, list) or not choices:
        raise LanguageModelError("Unexpected response: no choices")
    first = choices[0]  # pyright: ignore[reportUnknownVariableType]
    message = first.get("message") if isinstance(first, dict) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    content = message.get("content") if isinstance(message, dict) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if not isinstance(content, str) or not content.strip():
        raise LanguageModelError("Unexpected response: no message text")
    return content.strip()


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
        payload = {
            "model": self.model,
            "temperature": TEMPERATURE,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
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
                return message_text(response.json())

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
