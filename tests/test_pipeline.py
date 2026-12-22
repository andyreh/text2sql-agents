"""Pipeline wiring tests with a scripted fake LLM (no API key needed)."""

import dspy
from dspy.utils.dummies import DummyLM

from t2s.agents import Text2SQLPipeline

CLEAR = {"status": "clear", "precise_question": "Total units sold in 2025?", "message_to_user": ""}
GOOD_SQL = {"reasoning": "Sum units for 2025.",
            "sql": "SELECT SUM(units) AS units FROM sales WHERE strftime('%Y', sale_month) = '2025'"}
BAD_SQL = {"reasoning": "Use the volume column.", "sql": "SELECT SUM(volume) FROM sales"}
ANSWER = {"answer": "We sold 10,570 vehicles in 2025."}


def _run(db_path, answers, question="How many cars did we sell in 2025?", **kwargs):
    with dspy.context(lm=DummyLM(answers)):
        return Text2SQLPipeline(db_path, **kwargs)(question=question)


def test_happy_path(db_path):
    pred = _run(db_path, [CLEAR, GOOD_SQL, ANSWER])
    assert pred.status == "answered"
    assert pred.rows == [(10570,)]
    assert [s["agent"] for s in pred.trace] == [
        "clarifier", "sql_generator", "sql_validator", "executor", "result_formatter"]


def test_validator_feedback_triggers_self_correction(db_path):
    pred = _run(db_path, [CLEAR, BAD_SQL, GOOD_SQL, ANSWER])
    assert pred.status == "answered"
    validations = [s for s in pred.trace if s["agent"] == "sql_validator"]
    assert [v["output"]["ok"] for v in validations] == [False, True]
    assert "volume" in validations[0]["output"]["errors"][0]


def test_write_attempts_never_reach_the_database(db_path):
    delete = {"reasoning": "", "sql": "DELETE FROM sales"}
    pred = _run(db_path, [CLEAR, delete, delete, delete], max_retries=2)
    assert pred.status == "failed"
    assert not any(s["agent"] == "executor" for s in pred.trace)


def test_ambiguous_question_is_sent_back(db_path):
    ambiguous = {"status": "ambiguous", "precise_question": "",
                 "message_to_user": "Do you mean units or revenue, and for which period?"}
    pred = _run(db_path, [ambiguous], question="How are we doing?")
    assert pred.status == "ambiguous"
    assert "units or revenue" in pred.answer
    assert pred.sql is None
