"""The four agents and the pipeline that connects them.

clarifier -> SQL generator -> SQL validator -> (execute) -> result formatter

The clarifier, generator and formatter are DSPy programs, so their prompts can be
optimised against the evaluation set. The validator is deliberately *not* an LLM:
guardrails that decide what touches the database must be deterministic.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import dspy

from .data import DEFAULT_DB_PATH, ensure_database
from .executor import QueryError, run_query
from .schema import allowed_columns, load_semantic_layer, render_schema_context
from .validator import SQLValidator


# -- signatures ---------------------------------------------------------------

class Clarify(dspy.Signature):
    """You are the clarifier in a Text2SQL assistant for a car sales database.
    Decide whether the question can be answered with the data described in the schema context.
    - clear: answerable as asked. Restate it precisely with an explicit metric, filters and time range.
    - ambiguous: answerable only after one clarification, e.g. the metric or the time range is unclear.
      Ask exactly one short question back.
    - out_of_scope: the data cannot answer it, or the user asks to change data. Briefly say what the data covers.
    """

    question: str = dspy.InputField()
    schema_context: str = dspy.InputField(desc="tables, columns, business definitions")
    status: Literal["clear", "ambiguous", "out_of_scope"] = dspy.OutputField()
    precise_question: str = dspy.OutputField(desc="restated question if clear, otherwise empty")
    message_to_user: str = dspy.OutputField(desc="clarifying question or scope note; empty if clear")


class GenerateSQL(dspy.Signature):
    """Write exactly one SQLite SELECT query that answers the question.
    Use only tables and columns from the schema context and follow its business definitions.
    Return only the columns needed to answer. Never modify data. Return SQL only, no explanation.
    """

    question: str = dspy.InputField()
    schema_context: str = dspy.InputField()
    previous_attempt: str = dspy.InputField(
        desc="earlier SQL and the validator or database errors to fix; empty on the first try")
    sql: str = dspy.OutputField(desc="a single SQLite SELECT statement")


class FormatAnswer(dspy.Signature):
    """Answer the question in one to three sentences using only the query result.
    State units (vehicles, EUR, %) and the time range. If the result is empty, say so plainly.
    Do not invent numbers that are not in the result.
    """

    question: str = dspy.InputField()
    sql: str = dspy.InputField()
    result_table: str = dspy.InputField()
    answer: str = dspy.OutputField()


# -- trace --------------------------------------------------------------------

@dataclass
class Step:
    agent: str
    output: dict
    ms: float


@dataclass
class Trace:
    steps: list[Step] = field(default_factory=list)

    def add(self, agent: str, started: float, **output) -> None:
        self.steps.append(Step(agent, output, round((time.monotonic() - started) * 1000, 1)))

    def to_dicts(self) -> list[dict]:
        return [asdict(s) for s in self.steps]


# -- pipeline -----------------------------------------------------------------

class Text2SQLPipeline(dspy.Module):
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH, semantic_layer_path: str | Path | None = None,
                 max_retries: int = 2, max_rows: int = 200):
        super().__init__()
        self.db_path = Path(ensure_database(db_path))
        layer = load_semantic_layer(semantic_layer_path)
        self.schema_context = render_schema_context(self.db_path, layer)
        self.validator = SQLValidator(allowed_columns(self.db_path, layer), self.db_path, max_rows)
        self.max_retries = max_retries
        self.max_rows = max_rows

        self.clarify = dspy.Predict(Clarify)
        # explicit reasoning field: works the same with every model and ends up in the trace
        self.generate = dspy.ChainOfThought(GenerateSQL, rationale_field_type=str)
        self.format = dspy.Predict(FormatAnswer)

    def forward(self, question: str) -> dspy.Prediction:
        trace = Trace()

        t = time.monotonic()
        c = self.clarify(question=question, schema_context=self.schema_context)
        trace.add("clarifier", t, status=c.status, precise_question=c.precise_question,
                  message_to_user=c.message_to_user)
        if c.status != "clear":
            return self._result(c.status, c.message_to_user, trace)

        precise = (c.precise_question or "").strip() or question
        feedback, result, validation = "", None, None
        for attempt in range(1, self.max_retries + 2):
            t = time.monotonic()
            g = self.generate(question=precise, schema_context=self.schema_context, previous_attempt=feedback)
            trace.add("sql_generator", t, attempt=attempt, reasoning=g.reasoning, sql=g.sql)

            t = time.monotonic()
            validation = self.validator.validate(g.sql)
            trace.add("sql_validator", t, attempt=attempt, ok=validation.ok, sql=validation.sql,
                      errors=validation.errors, warnings=validation.warnings)
            if not validation.ok:
                feedback = f"SQL:\n{g.sql}\nValidator errors:\n{validation.feedback()}"
                continue

            t = time.monotonic()
            try:
                result = run_query(self.db_path, validation.sql, self.max_rows)
            except QueryError as e:
                trace.add("executor", t, attempt=attempt, error=str(e))
                feedback = f"SQL:\n{validation.sql}\nDatabase error: {e}"
                continue
            trace.add("executor", t, attempt=attempt, rows=len(result.rows), truncated=result.truncated)
            break

        if result is None:
            msg = ("I could not produce a valid query for this question. "
                   "Try rephrasing it or narrowing the time range.")
            return self._result("failed", msg, trace, precise_question=precise,
                                sql=validation.sql if validation else None)

        t = time.monotonic()
        f = self.format(question=precise, sql=validation.sql, result_table=result.to_markdown())
        trace.add("result_formatter", t, answer=f.answer)
        return self._result("answered", f.answer, trace, precise_question=precise, sql=validation.sql,
                            columns=result.columns, rows=result.rows, truncated=result.truncated)

    @staticmethod
    def _result(status: str, answer: str, trace: Trace, **extra) -> dspy.Prediction:
        fields = dict(precise_question=None, sql=None, columns=[], rows=[], truncated=False)
        fields.update(extra)
        return dspy.Prediction(status=status, answer=answer, trace=trace.to_dicts(), **fields)


def configure_lm(model: str | None = None, **kwargs) -> dspy.LM:
    """Configure DSPy with any LiteLLM model string (OpenAI, Anthropic, Databricks Model Serving, ...)."""
    model = model or os.environ.get("T2S_MODEL")
    if not model:
        raise SystemExit("No model configured. Set T2S_MODEL (e.g. openai/gpt-4o-mini, "
                         "anthropic/claude-sonnet-4-5 or databricks/<serving-endpoint>) or pass --model.")
    lm = dspy.LM(model, temperature=kwargs.pop("temperature", 0.0), **kwargs)
    dspy.configure(lm=lm)
    return lm
