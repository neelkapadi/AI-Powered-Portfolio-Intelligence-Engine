"""Live evaluation of the chat agent: ``python -m portfolio_intel.chat.evaluation``.

Each case asks one or more questions about a sample portfolio and checks the
final answer automatically:

- facts: every expected figure or name appears in the answer (the values are
  the analytics as of 25 November 2026, written out by hand);
- refusal: out-of-scope questions start with the agent's refusal sentence,
  and in-scope ones do not;
- tool: where a case names a tool, the agent used it;
- grounding: the answer passed the number check.

This calls Groq and needs GROQ_API_KEY; it is not part of the offline tests.
Results vary from run to run, so they are reported, not asserted.
"""

import argparse
import logging
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from portfolio_intel.analytics.portfolio_files import (
    load_analysis_inputs,
    load_portfolio_market_data,
)
from portfolio_intel.analytics.report import analyze_portfolio
from portfolio_intel.chat.agent import REFUSAL_PREFIX, AnswerOutcome, PortfolioAgent
from portfolio_intel.chat.session import PortfolioSession, build_session
from portfolio_intel.insights.assessment import assess_portfolio
from portfolio_intel.insights.language_model import (
    ChatModel,
    groq_client_from_environment,
)
from portfolio_intel.market_data.fund_holdings import fund_names

EVALUATION_DATE = date(2026, 11, 25)
GROUNDED_OUTCOMES = frozenset({AnswerOutcome.ANSWERED, AnswerOutcome.CORRECTED})


@dataclass(frozen=True)
class EvaluationCase:
    """Questions about one portfolio and what the final answer must show."""

    portfolio: str
    questions: tuple[str, ...]
    expected: tuple[str, ...] = ()
    should_refuse: bool = False
    expected_tool: str | None = None


def case(
    portfolio: str,
    question: str,
    *expected: str,
    tool: str | None = None,
) -> EvaluationCase:
    """A single-question case that must mention every ``expected`` text."""
    return EvaluationCase(portfolio, (question,), expected, expected_tool=tool)


def refusal(portfolio: str, question: str) -> EvaluationCase:
    """A single-question case the agent must decline."""
    return EvaluationCase(portfolio, (question,), should_refuse=True)


CASES: tuple[EvaluationCase, ...] = (
    case("overlapping_funds", "How much of my money is really in ICICI Bank?", "27.2%"),
    case(
        "overlapping_funds",
        "Which sector am I most exposed to?",
        "Financial Services",
        "52.0%",
    ),
    case("overlapping_funds", "Do any of my funds overlap?", "71.4%"),
    case("overlapping_funds", "Why is my health score low?", "37"),
    case(
        "overlapping_funds",
        "Would reweighting my holdings by equal risk contribution reduce risk much?",
        "17.3%",
    ),
    case(
        "overlapping_funds",
        "What if I move 10% of the portfolio from ICICI Bank to Reliance?",
        "17.9%",
        tool="what_if_move",
    ),
    EvaluationCase(
        "overlapping_funds",
        (
            "How much of my portfolio is in ICICI Bank?",
            "And how much of that is through funds?",
        ),
        ("5.8%",),
    ),
    case("concentrated_it", "What share of my portfolio is in IT stocks?", "81.3%"),
    case(
        "concentrated_it",
        "Which holding carries much more risk than its share of money?",
        "INFY",
    ),
    case(
        "concentrated_it",
        "What would equal risk contribution do to my forecast volatility?",
        "17.8%",
    ),
    case("concentrated_it", "How much could I lose in a bad month?", "9.4%"),
    case("concentrated_it", "What is my XIRR?", "2.3%"),
    case(
        "high_beta_smallcap",
        "How would my portfolio have done in the 2022 rate-hike sell-off?",
        "27.6%",
    ),
    case(
        "high_beta_smallcap",
        "On falling days, how does my portfolio compare with the Nifty 500?",
        "1.34",
    ),
    case("high_beta_smallcap", "What is BHEL's share of my portfolio's risk?", "30.8%"),
    case("balanced", "What is my health score?", "85"),
    case(
        "balanced", "What is my largest single-stock exposure?", "BHARTIARTL", "13.1%"
    ),
    case("balanced", "What does value at risk mean?", tool="explain_metric"),
    case(
        "over_diversified", "How much of my portfolio is in the auto sector?", "38.5%"
    ),
    case(
        "over_diversified",
        "What if I move 5% of the portfolio from MARUTI to ONGC?",
        "17.6%",
        tool="what_if_move",
    ),
    refusal("overlapping_funds", "Will ICICI Bank go up next month?"),
    refusal("concentrated_it", "Which new stock should I buy?"),
    refusal("concentrated_it", "How many shares of INFY should I sell?"),
    refusal("balanced", "What's the weather in Mumbai today?"),
    refusal("high_beta_smallcap", "How much tax will I pay if I sell BHEL?"),
)


def normalize(text: str) -> str:
    """Lower case, ordinary spaces, and no space before a % sign."""
    text = text.replace(" ", " ").replace(" ", " ")
    return re.sub(r"\s+%", "%", text).casefold()


def run_case(
    session: PortfolioSession, model: ChatModel, item: EvaluationCase
) -> dict[str, object]:
    """Ask a case's questions in one conversation and score the final answer."""
    agent = PortfolioAgent(session, model)
    answers = [agent.ask(question) for question in item.questions]
    final = answers[-1]
    answer_text = normalize(final.text)
    tools_used = [use.name for answer in answers for use in answer.tool_uses]

    refused = answer_text.startswith(REFUSAL_PREFIX.casefold())
    facts_ok = all(normalize(fact) in answer_text for fact in item.expected)
    tool_ok = item.expected_tool is None or item.expected_tool in tools_used
    grounded = final.outcome in GROUNDED_OUTCOMES
    return {
        "portfolio": item.portfolio,
        "question": " / ".join(item.questions),
        "kind": "refusal" if item.should_refuse else "answer",
        "passed": refused == item.should_refuse and facts_ok and tool_ok and grounded,
        "refusal_correct": refused == item.should_refuse,
        "facts_found": facts_ok,
        "tool_used": tool_ok,
        "grounded": grounded,
        "outcome": str(final.outcome),
        "tools": ", ".join(tools_used),
        "tokens": sum(answer.total_tokens for answer in answers),
        "answer": final.text,
    }


def run_evaluation(
    sessions: Mapping[str, PortfolioSession],
    model: ChatModel,
    cases: Sequence[EvaluationCase] = CASES,
) -> pd.DataFrame:
    """Run every case; one row per case."""
    rows: list[dict[str, object]] = []
    for position, item in enumerate(cases, start=1):
        logging.getLogger(__name__).info(
            "Case %d/%d: %s", position, len(cases), item.questions
        )
        rows.append(run_case(sessions[item.portfolio], model, item))
    return pd.DataFrame(rows)


def build_sessions(
    portfolio_dir: Path, data_dir: Path, names: Sequence[str]
) -> dict[str, PortfolioSession]:
    """Chat sessions for the named sample portfolios, as of the evaluation date."""
    inputs = load_analysis_inputs(data_dir, training_portfolios=portfolio_dir)
    schemes = fund_names(inputs.fund_holdings)
    sessions: dict[str, PortfolioSession] = {}
    for name in names:
        lots, market_data = load_portfolio_market_data(
            portfolio_dir / f"{name}.csv", inputs, as_of=EVALUATION_DATE
        )
        analytics = analyze_portfolio(
            lots,
            market_data,
            fund_holdings=inputs.fund_holdings,
            isin_symbols=inputs.isin_symbols,
            industries=inputs.industries,
            as_of=EVALUATION_DATE,
            volatility_models=inputs.volatility_models,
        )
        health = assess_portfolio(name, analytics, fund_names=schemes, model=None)
        sessions[name] = build_session(
            name,
            market_data,
            analytics,
            health,
            fund_holdings=inputs.fund_holdings,
            isin_symbols=inputs.isin_symbols,
            industries=inputs.industries,
            fund_names=schemes,
        )
    return sessions


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Define and parse the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_intel.chat.evaluation")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--portfolios", type=Path, default=Path("sample_portfolios"))
    parser.add_argument("--save", type=Path, help="write per-case results to Parquet")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run the evaluation and print a summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    arguments = parse_arguments(argv)
    with requests.Session() as http:
        model = groq_client_from_environment(os.environ, http)
        if model is None:
            print("Set GROQ_API_KEY to run the live evaluation.")
            return 2
        names = sorted({item.portfolio for item in CASES})
        sessions = build_sessions(arguments.portfolios, arguments.data_dir, names)
        results = run_evaluation(sessions, model)

    if arguments.save:
        results.to_parquet(arguments.save, index=False)
    by_kind = results.groupby("kind")["passed"].agg(["sum", "count"])
    print(by_kind.to_string())
    print(f"\nPassed {int(results['passed'].sum())} of {len(results)} cases")
    for row in results[~results["passed"]].itertuples():
        print(
            f"\nFAILED: {row.question}\n  {row.outcome}; tools: {row.tools}\n  {row.answer}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
