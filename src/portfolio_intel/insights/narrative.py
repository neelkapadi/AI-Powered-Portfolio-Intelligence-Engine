"""A short plain-English summary of a portfolio's health, written from facts only.

The language model sees only the computed score and insights, never raw
data, and is told to copy numbers exactly. Its answer is then checked: every
number in it must appear in the facts. A summary that fails the check, or
cannot be produced, is replaced by a fixed template, so the summary never
states a figure the analytics did not compute.
"""

import logging
import re
from dataclasses import dataclass
from enum import StrEnum

from portfolio_intel.disclaimer import DISCLAIMER
from portfolio_intel.insights.health_score import HealthScore
from portfolio_intel.insights.language_model import LanguageModel, LanguageModelError
from portfolio_intel.insights.rules import Insight

logger = logging.getLogger(__name__)

NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")
MAX_INSIGHTS_IN_TEMPLATE = 3

SYSTEM_PROMPT = """\
You write short summaries of investment portfolios for retail investors in India.

Rules:
- Use only the facts in the user's message. Add no outside knowledge.
- Copy every number exactly as written in the facts, including decimals and \
the % sign. Do not round, compute or invent numbers, and do not write numbers \
as words.
- State each finding as written. Do not reinterpret a figure (a share of the \
portfolio is not a correlation), do not combine figures from different \
findings into one claim, and do not say one action causes another finding's \
result.
- Do not say the portfolio breaks a rule or limit; limits in the facts are \
reference points only.
- Mention only the directions given in the facts. Never name a security to \
buy that the facts do not mention, and never give a quantity to trade.
- The tags [HIGH], [MEDIUM], [LOW] and [INFO] only rank the findings; do \
not copy them.
- Write naturally in your own words while keeping each finding's meaning: \
two or three short paragraphs, under 130 words in total: the overall \
health, the two or three most important findings, then what could be done.
- Plain text only: no headings, lists or markdown."""


class SummarySource(StrEnum):
    """Who wrote the summary."""

    LANGUAGE_MODEL = "language model"
    TEMPLATE = "template"


@dataclass(frozen=True)
class Summary:
    """The summary text (disclaimer included) and how it was produced.

    ``rejected_numbers`` lists figures a model answer invented, when that is
    why the template was used.
    """

    text: str
    source: SummarySource
    rejected_numbers: tuple[str, ...]


def build_facts(name: str, score: HealthScore, insights: list[Insight]) -> str:
    """The facts a summary may use, as compact plain text."""
    lines = [
        f"Portfolio: {name}",
        f"Health score: {score.total:.0f} out of 100 ({score.band})",
        "Component scores out of 100: "
        + "; ".join(f"{c.component} {c.score:.0f}" for c in score.components),
        "Findings, most important first:",
    ]
    for position, insight in enumerate(insights, start=1):
        lines.append(
            f"{position}. [{insight.severity.name}] {insight.title}. "
            f"{insight.detail} Possible direction: {insight.action}"
        )
    return "\n".join(lines)


def numbers_in(text: str) -> set[str]:
    """Every number in ``text``, with thousands separators removed."""
    return {match.replace(",", "") for match in NUMBER_PATTERN.findall(text)}


def ungrounded_numbers(answer: str, facts: str) -> list[str]:
    """Numbers in ``answer`` that do not appear anywhere in ``facts``."""
    return sorted(numbers_in(answer) - numbers_in(facts))


def template_summary(score: HealthScore, insights: list[Insight]) -> str:
    """A fixed-wording summary built directly from the score and insights."""
    strongest = max(score.components, key=lambda c: c.score)
    weakest = min(score.components, key=lambda c: c.score)
    lines = [
        f"Health score {score.total:.0f} out of 100 ({score.band}). "
        f"Strongest area: {strongest.component} ({strongest.score:.0f}); "
        f"weakest: {weakest.component} ({weakest.score:.0f})."
    ]
    for insight in insights[:MAX_INSIGHTS_IN_TEMPLATE]:
        lines.append(f"- {insight.title}.")
    if insights:
        # A blank line ends the bullet list, so Markdown does not merge them.
        lines.extend(["", f"Possible direction: {insights[0].action}"])
    return "\n".join(lines)


def write_summary(
    name: str,
    score: HealthScore,
    insights: list[Insight],
    *,
    model: LanguageModel | None,
) -> Summary:
    """Summary by the language model when available and grounded, else the template."""
    template = f"{template_summary(score, insights)}\n\n{DISCLAIMER}"
    if model is None:
        return Summary(template, SummarySource.TEMPLATE, ())

    facts = build_facts(name, score, insights)
    try:
        answer = model.complete(system=SYSTEM_PROMPT, user=facts)
    except LanguageModelError as exc:
        logger.warning("No model summary for %s (%s); using the template", name, exc)
        return Summary(template, SummarySource.TEMPLATE, ())

    # Reject the whole answer if it states any number the facts do not contain.
    invented = ungrounded_numbers(answer, facts)
    if invented:
        logger.warning(
            "Model summary for %s contained numbers not in the facts %s; "
            "using the template",
            name,
            invented,
        )
        return Summary(template, SummarySource.TEMPLATE, tuple(invented))
    return Summary(f"{answer}\n\n{DISCLAIMER}", SummarySource.LANGUAGE_MODEL, ())
