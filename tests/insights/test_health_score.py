import pytest

from portfolio_intel.insights.health_score import (
    Component,
    linear_score,
    score_band,
    score_health,
)
from tests.insights.measures_factory import make_measures


@pytest.mark.parametrize(
    ("value", "expected"),
    [(20, 100), (30, 100), (5, 0), (0, 0), (12.5, 50)],
)
def test_higher_is_better_criterion_is_linear_between_thresholds(
    value: float, expected: float
) -> None:
    assert linear_score(value, good=20, poor=5) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("value", "expected"), [(0.10, 100), (0.30, 0), (0.20, 50), (0.05, 100)]
)
def test_lower_is_better_criterion_is_linear_between_thresholds(
    value: float, expected: float
) -> None:
    assert linear_score(value, good=0.10, poor=0.30) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("total", "band"),
    [
        (80, "Healthy"),
        (79.9, "Fair"),
        (60, "Fair"),
        (40, "Needs attention"),
        (39, "At risk"),
    ],
)
def test_bands_start_at_80_60_and_40(total: float, band: str) -> None:
    assert score_band(total) == band


def test_portfolio_meeting_every_good_threshold_scores_100() -> None:
    score = score_health(make_measures())

    assert score.total == pytest.approx(100)
    assert score.band == "Healthy"


def test_unmeasured_component_is_dropped_and_weights_rescaled() -> None:
    # Diversification at 0, market risk unmeasured, everything else at 100:
    # (0.20 + 0.15 + 0.10) x 100 / (0.30 + 0.20 + 0.15 + 0.10) = 60.
    measures = make_measures(
        effective_stocks=5.0,
        largest_bet_weight=0.80,
        largest_sector_weight=0.50,
        forecast_volatility=None,
        value_at_risk_95=None,
        worst_replay=None,
    )

    score = score_health(measures)

    assert [c.component for c in score.components] == [
        Component.DIVERSIFICATION,
        Component.RISK_CONCENTRATION,
        Component.EFFICIENCY,
        Component.STRUCTURE,
    ]
    assert score.total == pytest.approx(60)


def test_portfolio_without_funds_is_scored_without_fund_overlap() -> None:
    score = score_health(make_measures(largest_fund_overlap=None))

    structure = next(c for c in score.components if c.component is Component.STRUCTURE)
    assert [c.name for c in structure.criteria] == ["Holdings duplicating another"]
