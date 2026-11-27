from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest
import requests

from portfolio_intel.insights.language_model import (
    DEFAULT_MODEL,
    GROQ_CHAT_URL,
    GroqClient,
    LanguageModelError,
    ToolCall,
    groq_client_from_environment,
)

TEST_KEY = "test-key-not-real"


@dataclass
class FakeResponse:
    status_code: int
    body: object = None
    headers: dict[str, str] = field(default_factory=dict[str, str])

    def json(self) -> object:
        return self.body


@dataclass
class FakeSession:
    """Replays scripted responses and records each request."""

    outcomes: list[FakeResponse | requests.RequestException]
    requests: list[dict[str, object]] = field(default_factory=list[dict[str, object]])

    def post(
        self, url: str, *, headers: Mapping[str, str], json: object, timeout: float
    ) -> FakeResponse:
        self.requests.append({"url": url, "headers": dict(headers), "json": json})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, requests.RequestException):
            raise outcome
        return outcome


def reply(text: str) -> FakeResponse:
    return FakeResponse(200, {"choices": [{"message": {"content": text}}]})


def make_client(session: FakeSession, waits: list[float]) -> GroqClient:
    return GroqClient(api_key=TEST_KEY, session=session, sleep=waits.append)


def test_successful_reply_returns_the_message_text() -> None:
    session = FakeSession([reply("  All good.  ")])

    text = make_client(session, []).complete(system="rules", user="facts")

    assert text == "All good."
    sent = session.requests[0]
    assert sent["url"] == GROQ_CHAT_URL
    assert sent["headers"] == {"Authorization": f"Bearer {TEST_KEY}"}
    assert sent["json"]["model"] == DEFAULT_MODEL  # pyright: ignore[reportIndexIssue, reportUnknownMemberType]


def test_rate_limit_waits_as_long_as_groq_asks_then_retries() -> None:
    session = FakeSession(
        [FakeResponse(429, headers={"retry-after": "7"}), reply("Done.")]
    )
    waits: list[float] = []

    text = make_client(session, waits).complete(system="rules", user="facts")

    assert text == "Done."
    assert waits == [7.0]


def test_authorization_failure_is_not_retried_and_hides_the_key() -> None:
    session = FakeSession([FakeResponse(401)])

    with pytest.raises(LanguageModelError, match="HTTP 401") as raised:
        make_client(session, []).complete(system="rules", user="facts")

    assert len(session.requests) == 1
    assert TEST_KEY not in str(raised.value)


def test_persistent_server_errors_give_up_after_five_attempts() -> None:
    session = FakeSession([FakeResponse(503)] * 5)
    waits: list[float] = []

    with pytest.raises(LanguageModelError, match="after 5 attempts"):
        make_client(session, waits).complete(system="rules", user="facts")

    assert waits == [2.0, 4.0, 8.0, 16.0]


def test_connection_error_is_retried() -> None:
    session = FakeSession([requests.ConnectionError("down"), reply("Back.")])

    assert make_client(session, []).complete(system="rules", user="facts") == "Back."


@pytest.mark.parametrize(
    "body",
    [[], {"choices": []}, {"choices": [{"message": {"content": "  "}}]}, {"x": 1}],
)
def test_unexpected_body_raises(body: object) -> None:
    session = FakeSession([FakeResponse(200, body)])

    with pytest.raises(LanguageModelError, match="Unexpected response"):
        make_client(session, []).complete(system="rules", user="facts")


def test_no_key_means_no_client() -> None:
    assert groq_client_from_environment({"GROQ_API_KEY": "  "}, FakeSession([])) is None


def test_model_can_be_changed_from_the_environment() -> None:
    client = groq_client_from_environment(
        {"GROQ_API_KEY": TEST_KEY, "GROQ_MODEL": "llama-3.3-70b-versatile"},
        FakeSession([]),
    )

    assert client is not None
    assert client.model == "llama-3.3-70b-versatile"
    assert TEST_KEY not in repr(client)


def test_chat_returns_tool_calls_and_token_usage() -> None:
    body = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-7",
                            "type": "function",
                            "function": {"name": "get_risk", "arguments": "{}"},
                        }
                    ],
                }
            }
        ],
        "usage": {"total_tokens": 1234},
    }
    session = FakeSession([FakeResponse(200, body)])

    reply = make_client(session, []).chat([{"role": "user", "content": "q"}], [])

    assert reply.content == ""
    assert reply.tool_calls == (ToolCall("call-7", "get_risk", "{}"),)
    assert reply.total_tokens == 1234
    assert session.requests[0]["json"]["tools"] == []  # pyright: ignore[reportIndexIssue, reportUnknownMemberType]


def test_malformed_tool_call_raises() -> None:
    body: dict[str, object] = {
        "choices": [{"message": {"tool_calls": [{"id": "x", "function": {}}]}}]
    }
    session = FakeSession([FakeResponse(200, body)])

    with pytest.raises(LanguageModelError, match="malformed tool call"):
        make_client(session, []).chat([{"role": "user", "content": "q"}], [])
