import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pytest

from portfolio_intel.chat.agent import (
    HISTORY_TURNS,
    MAX_TOOL_ROUNDS,
    UNRELIABLE_ANSWER,
    AnswerOutcome,
    PortfolioAgent,
)
from portfolio_intel.chat.session import PortfolioSession
from portfolio_intel.disclaimer import DISCLAIMER
from portfolio_intel.insights.language_model import (
    ChatReply,
    LanguageModelError,
    ToolCall,
)
from tests.chat.session_factory import make_session


@dataclass
class ScriptedModel:
    """Replies from a script and records every conversation it was sent."""

    replies: list[ChatReply | LanguageModelError]
    conversations: list[list[dict[str, object]]] = field(
        default_factory=list[list[dict[str, object]]]
    )

    def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]],
    ) -> ChatReply:
        self.conversations.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, LanguageModelError):
            raise reply
        return reply


def text(content: str) -> ChatReply:
    return ChatReply(content=content, tool_calls=(), total_tokens=100)


def call(name: str, arguments: str = "{}", call_id: str = "call-1") -> ChatReply:
    return ChatReply(
        content="", tool_calls=(ToolCall(call_id, name, arguments),), total_tokens=50
    )


@pytest.fixture(scope="module")
def session() -> PortfolioSession:
    return make_session()


def abc_share(session: PortfolioSession) -> str:
    abc = next(e for e in session.analytics.look_through if e.symbol == "ABC")
    return f"{abc.total_weight:.1%}"


def test_answer_after_a_tool_call_is_grounded(session: PortfolioSession) -> None:
    share = abc_share(session)
    model = ScriptedModel(
        [
            call("get_exposure", '{"name": "ABC"}'),
            text(f"ABC is {share} of your money."),
        ]
    )

    answer = PortfolioAgent(session, model).ask("How much is in ABC?")

    assert answer.outcome is AnswerOutcome.ANSWERED
    assert answer.text == f"ABC is {share} of your money.\n\n{DISCLAIMER}"
    assert [use.name for use in answer.tool_uses] == ["get_exposure"]
    assert answer.total_tokens == 150
    tool_message = model.conversations[1][-1]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call-1"
    assert share in str(tool_message["content"])


def test_invented_number_is_corrected_once(session: PortfolioSession) -> None:
    share = abc_share(session)
    model = ScriptedModel(
        [
            call("get_exposure", '{"name": "ABC"}'),
            text("ABC is about 99.9% of your money."),
            text(f"ABC is {share} of your money."),
        ]
    )

    answer = PortfolioAgent(session, model).ask("How much is in ABC?")

    assert answer.outcome is AnswerOutcome.CORRECTED
    correction = model.conversations[2][-1]
    assert correction["role"] == "user"
    assert "99.9" in str(correction["content"])


def test_answer_still_invented_after_correction_is_withheld(
    session: PortfolioSession,
) -> None:
    model = ScriptedModel([text("It is 12.3%."), text("Fine, it is 45.6%.")])

    answer = PortfolioAgent(session, model).ask("How much is in ABC?")

    assert answer.outcome is AnswerOutcome.UNRELIABLE
    assert answer.text.startswith(UNRELIABLE_ANSWER)
    assert answer.invented_numbers == ("45.6",)


def test_numbers_from_the_question_count_as_grounded(session: PortfolioSession) -> None:
    model = ScriptedModel([text("Moving 10% would need the what-if tool.")])

    answer = PortfolioAgent(session, model).ask("What if I move 10% to the fund?")

    assert answer.outcome is AnswerOutcome.ANSWERED


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("get_secrets", "{}", "Unknown tool"),
        ("get_exposure", "not json", "JSON object"),
        ("get_exposure", "[1, 2]", "JSON object"),
        ("explain_metric", "{}", "non-empty string"),
    ],
)
def test_tool_problems_are_reported_to_the_model(
    session: PortfolioSession, name: str, arguments: str, error: str
) -> None:
    model = ScriptedModel(
        [call(name, arguments), text("Sorry, I could not look that up.")]
    )

    answer = PortfolioAgent(session, model).ask("How much is in ABC?")

    result = json.loads(answer.tool_uses[0].result)
    assert error in result["error"]
    assert answer.outcome is AnswerOutcome.ANSWERED


def test_endless_tool_calls_stop_at_the_limit(session: PortfolioSession) -> None:
    model = ScriptedModel([call("get_overview")] * (MAX_TOOL_ROUNDS + 1))

    answer = PortfolioAgent(session, model).ask("Tell me everything.")

    assert answer.outcome is AnswerOutcome.TOOL_LIMIT
    assert len(answer.tool_uses) == MAX_TOOL_ROUNDS + 1
    assert model.replies == []


def test_unavailable_model_is_reported_and_not_remembered(
    session: PortfolioSession,
) -> None:
    agent = PortfolioAgent(session, ScriptedModel([LanguageModelError("down")]))

    answer = agent.ask("How much is in ABC?")

    assert answer.outcome is AnswerOutcome.UNAVAILABLE
    assert agent.history == []


def test_only_recent_turns_are_sent_as_context(session: PortfolioSession) -> None:
    questions = [f"Question {n}" for n in range(HISTORY_TURNS + 2)]
    model = ScriptedModel([text("Noted.") for _ in questions])
    agent = PortfolioAgent(session, model)

    for question in questions:
        agent.ask(question)

    last = model.conversations[-1]
    user_messages = [m["content"] for m in last if m["role"] == "user"]
    assert user_messages == questions[-(HISTORY_TURNS + 1) :]
    assert last[0]["role"] == "system"
