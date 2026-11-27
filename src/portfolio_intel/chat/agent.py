"""The chat agent: a plain tool-calling loop with guard rails.

For each question the model may call tools (at most six rounds), then
answers. The answer is checked like the Part 7 summary: every number in it
must appear in a tool result or in the user's own words. A failing answer
gets one correction round; if it still fails, the agent says it cannot answer
reliably instead of showing invented figures.

No agent framework is used: the loop is short, every step is visible, and the
project needs nothing a framework would add (AGENTS.md section 1).
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import cast

from portfolio_intel.chat.session import PortfolioSession
from portfolio_intel.chat.tools import TOOLS, Tool, ToolArgumentError
from portfolio_intel.disclaimer import DISCLAIMER
from portfolio_intel.insights.language_model import (
    ChatModel,
    ChatReply,
    LanguageModelError,
)
from portfolio_intel.insights.narrative import ungrounded_numbers

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 6
# Earlier questions and answers kept as context; tool results are not kept,
# which keeps requests inside the free tier's tokens-per-minute limit.
HISTORY_TURNS = 4
REFUSAL_PREFIX = "I can't help with that"

SYSTEM_PROMPT = """\
You answer questions about one investor's portfolio ("{name}", data as of \
{as_of}) in the Arihant Plus app.

Rules:
- Get every fact from the tools. Call a tool before answering any question \
about the portfolio; never answer from memory.
- Copy numbers exactly as the tools give them, including decimals and the % \
sign. Do not compute, round or convert numbers.
- Keep each number's meaning from its label: a share of money is not a share \
of risk, and money held directly is not money held through funds. If the \
tools do not give a figure, say so instead of using a different one.
- Past crises and stress tests (for example the COVID crash or the 2022 \
sell-off) are in scope: they replay today's holdings, so use get_risk.
- For questions about moving money between existing holdings, use \
what_if_move. You cannot add new securities.
- Present suggestions as possibilities with their trade-offs, never as \
instructions.
- Out of scope: predicting prices or returns, recommending securities the \
portfolio does not hold, numbers of shares to trade, tax or legal advice, \
and anything unrelated to this portfolio. For these, start your reply with \
exactly "{refusal}" and say briefly what you can help with.
- Be concise: under 120 words, plain text, no tables or markdown."""

CORRECTION_PROMPT = (
    "Your answer contains numbers that do not appear in any tool result: {numbers}. "
    "Answer again using only numbers copied exactly from the tool results."
)
UNRELIABLE_ANSWER = (
    "I couldn't give a reliable answer to that from this portfolio's analytics. "
    "Try asking about its holdings, risk, health score or a specific stock or sector."
)
TOOL_LIMIT_ANSWER = (
    "That needed more steps than I can take for one question. "
    "Try asking about one thing at a time."
)
UNAVAILABLE_ANSWER = "The assistant is unavailable right now; please try again later."


class AnswerOutcome(StrEnum):
    """How the final answer was reached."""

    ANSWERED = "answered"
    CORRECTED = "answered after correction"
    UNRELIABLE = "withheld: invented numbers"
    TOOL_LIMIT = "withheld: too many tool calls"
    UNAVAILABLE = "model unavailable"


@dataclass(frozen=True)
class ToolUse:
    """One tool call the model made and what it returned."""

    name: str
    arguments: str
    result: str


@dataclass(frozen=True)
class AgentAnswer:
    """The answer shown to the user (disclaimer included) and how it was reached."""

    text: str
    outcome: AnswerOutcome
    tool_uses: tuple[ToolUse, ...]
    invented_numbers: tuple[str, ...]
    total_tokens: int


def run_tool(
    session: PortfolioSession, tools: Sequence[Tool], name: str, arguments: str
) -> str:
    """Run one requested tool; problems are reported to the model as errors."""
    tool = next((t for t in tools if t.name == name), None)
    if tool is None:
        return json.dumps({"error": f"Unknown tool '{name}'"})
    try:
        parsed: object = json.loads(arguments) if arguments.strip() else {}
    except json.JSONDecodeError:
        return json.dumps({"error": "Arguments must be a JSON object"})
    if not isinstance(parsed, dict):
        return json.dumps({"error": "Arguments must be a JSON object"})
    try:
        result = tool.run(session, cast(dict[str, object], parsed))
    except ToolArgumentError as exc:
        return json.dumps({"error": str(exc)})
    return json.dumps(result, ensure_ascii=False)


def assistant_message(reply: ChatReply) -> dict[str, object]:
    """The model's turn as it must be sent back in the conversation."""
    message: dict[str, object] = {"role": "assistant", "content": reply.content}
    if reply.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in reply.tool_calls
        ]
    return message


@dataclass
class PortfolioAgent:
    """Answers a conversation's questions about one portfolio."""

    session: PortfolioSession
    model: ChatModel
    tools: Sequence[Tool] = TOOLS
    history: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    evidence: list[str] = field(default_factory=list[str])

    def ask(self, question: str) -> AgentAnswer:
        """Answer one question, using earlier turns as context."""
        system = SYSTEM_PROMPT.format(
            name=self.session.name,
            as_of=self.session.analytics.performance.as_of.isoformat(),
            refusal=REFUSAL_PREFIX,
        )
        messages: list[dict[str, object]] = [{"role": "system", "content": system}]
        for past_question, past_answer in self.history[-HISTORY_TURNS:]:
            messages.append({"role": "user", "content": past_question})
            messages.append({"role": "assistant", "content": past_answer})
        messages.append({"role": "user", "content": question})
        self.evidence.append(question)

        schemas = [tool.schema() for tool in self.tools]
        tool_uses: list[ToolUse] = []
        tokens = 0
        corrected = False
        invented: list[str] = []

        for _ in range(MAX_TOOL_ROUNDS + 1):
            try:
                reply = self.model.chat(messages, schemas)
            except LanguageModelError as exc:
                logger.warning("Chat model unavailable (%s)", exc)
                return self.finish(
                    question,
                    UNAVAILABLE_ANSWER,
                    AnswerOutcome.UNAVAILABLE,
                    tool_uses,
                    invented,
                    tokens,
                    remember=False,
                )
            tokens += reply.total_tokens
            messages.append(assistant_message(reply))

            # Run every requested tool and let the model read the results.
            if reply.tool_calls:
                for call in reply.tool_calls:
                    result = run_tool(
                        self.session, self.tools, call.name, call.arguments
                    )
                    tool_uses.append(ToolUse(call.name, call.arguments, result))
                    self.evidence.append(result)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": result,
                        }
                    )
                continue

            # A final answer: accept it only if every number is grounded.
            invented = ungrounded_numbers(reply.content, "\n".join(self.evidence))
            if not invented:
                outcome = (
                    AnswerOutcome.CORRECTED if corrected else AnswerOutcome.ANSWERED
                )
                return self.finish(
                    question, reply.content, outcome, tool_uses, [], tokens
                )
            if corrected:
                logger.warning("Answer withheld; invented numbers %s", invented)
                return self.finish(
                    question,
                    UNRELIABLE_ANSWER,
                    AnswerOutcome.UNRELIABLE,
                    tool_uses,
                    invented,
                    tokens,
                )
            corrected = True
            messages.append(
                {
                    "role": "user",
                    "content": CORRECTION_PROMPT.format(numbers=", ".join(invented)),
                }
            )

        return self.finish(
            question,
            TOOL_LIMIT_ANSWER,
            AnswerOutcome.TOOL_LIMIT,
            tool_uses,
            invented,
            tokens,
        )

    def finish(
        self,
        question: str,
        answer: str,
        outcome: AnswerOutcome,
        tool_uses: list[ToolUse],
        invented: list[str],
        tokens: int,
        *,
        remember: bool = True,
    ) -> AgentAnswer:
        """Record the turn and wrap the answer with the disclaimer."""
        if remember:
            self.history.append((question, answer))
        return AgentAnswer(
            text=f"{answer}\n\n{DISCLAIMER}",
            outcome=outcome,
            tool_uses=tuple(tool_uses),
            invented_numbers=tuple(invented),
            total_tokens=tokens,
        )
