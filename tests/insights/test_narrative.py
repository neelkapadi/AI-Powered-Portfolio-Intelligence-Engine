from dataclasses import dataclass, field

from portfolio_intel.disclaimer import DISCLAIMER
from portfolio_intel.insights.health_score import score_health
from portfolio_intel.insights.language_model import LanguageModelError
from portfolio_intel.insights.narrative import (
    SummarySource,
    build_facts,
    numbers_in,
    ungrounded_numbers,
    write_summary,
)
from portfolio_intel.insights.rules import Insight, Severity
from tests.insights.measures_factory import make_measures

INSIGHTS = [
    Insight(
        category="Concentration",
        severity=Severity.HIGH,
        title="ICICIBANK is 27.2% of the portfolio after looking through funds",
        detail="21.4% is held directly and 5.8% through mutual funds.",
        action="Keeping any one company near 10% limits the damage.",
    )
]
SCORE = score_health(make_measures())


@dataclass
class FakeModel:
    answer: str | None
    prompts: list[str] = field(default_factory=list[str])

    def complete(self, *, system: str, user: str) -> str:
        self.prompts.append(user)
        if self.answer is None:
            raise LanguageModelError("Groq could not be reached")
        return self.answer


def test_numbers_ignore_thousands_separators() -> None:
    assert numbers_in("about Rs 2,61,500 or 8.9%") == {"261500", "8.9"}


def test_rounded_figure_counts_as_invented() -> None:
    facts = "ICICIBANK is 27.2% of the portfolio"

    assert ungrounded_numbers("ICICIBANK is about 27% of it", facts) == ["27"]
    assert ungrounded_numbers("ICICIBANK is 27.2% of it", facts) == []


def test_facts_list_the_score_and_every_insight() -> None:
    facts = build_facts("demo", SCORE, INSIGHTS)

    assert "Health score: 100 out of 100 (Healthy)" in facts
    assert "1. [HIGH] ICICIBANK is 27.2% of the portfolio" in facts


def test_grounded_answer_is_used_with_the_disclaimer() -> None:
    model = FakeModel("The portfolio scores 100 out of 100. ICICIBANK is 27.2% of it.")

    summary = write_summary("demo", SCORE, INSIGHTS, model=model)

    assert summary.source is SummarySource.LANGUAGE_MODEL
    assert summary.text.endswith(DISCLAIMER)
    assert "27.2%" in model.prompts[0]


def test_answer_with_an_invented_number_falls_back_to_the_template() -> None:
    model = FakeModel("ICICIBANK is 30% of the portfolio.")

    summary = write_summary("demo", SCORE, INSIGHTS, model=model)

    assert summary.source is SummarySource.TEMPLATE
    assert summary.rejected_numbers == ("30",)
    assert "- ICICIBANK is 27.2% of the portfolio after looking through funds." in (
        summary.text
    )


def test_unavailable_model_falls_back_to_the_template() -> None:
    summary = write_summary("demo", SCORE, INSIGHTS, model=FakeModel(None))

    assert summary.source is SummarySource.TEMPLATE
    assert summary.text.startswith("Health score 100 out of 100 (Healthy).")
    assert summary.text.endswith(DISCLAIMER)


def test_without_a_model_the_template_is_used() -> None:
    summary = write_summary("demo", SCORE, [], model=None)

    assert summary.source is SummarySource.TEMPLATE
    assert "Possible direction" not in summary.text
