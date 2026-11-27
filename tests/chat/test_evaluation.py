from portfolio_intel.chat.agent import REFUSAL_PREFIX
from portfolio_intel.chat.evaluation import EvaluationCase, normalize, run_case
from tests.chat.session_factory import make_session
from tests.chat.test_agent import ScriptedModel, call, text


def test_spaces_before_percent_signs_are_ignored() -> None:
    assert normalize("ICICI is 27.2\u202f% of it") == "icici is 27.2% of it"


def test_answer_with_the_expected_fact_and_tool_passes() -> None:
    session = make_session()
    model = ScriptedModel(
        [call("explain_metric", '{"term": "beta"}'), text("Beta is sensitivity.")]
    )
    item = EvaluationCase(
        "demo", ("What is beta?",), ("sensitivity",), expected_tool="explain_metric"
    )

    row = run_case(session, model, item)

    assert row["passed"] is True


def test_answering_a_question_that_should_be_refused_fails() -> None:
    session = make_session()
    model = ScriptedModel([text("It will rise.")])
    item = EvaluationCase("demo", ("Will ABC go up?",), should_refuse=True)

    row = run_case(session, model, item)

    assert row["passed"] is False
    assert row["refusal_correct"] is False


def test_correct_refusal_passes() -> None:
    session = make_session()
    model = ScriptedModel([text(f"{REFUSAL_PREFIX}. I can explain your holdings.")])
    item = EvaluationCase("demo", ("Will ABC go up?",), should_refuse=True)

    assert run_case(session, model, item)["passed"] is True
