"""Command line interface: t2s init-db | schema | validate | ask | eval | optimize."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .data import DEFAULT_DB_PATH, build_database, ensure_database


def _cmd_init_db(args) -> None:
    path = build_database(args.db, overwrite=True)
    print(f"Synthetic database written to {path}")


def _cmd_schema(args) -> None:
    from .schema import render_schema_context
    print(render_schema_context(ensure_database(args.db)))


def _cmd_validate(args) -> None:
    from .schema import allowed_columns, load_semantic_layer
    from .validator import SQLValidator
    db = ensure_database(args.db)
    result = SQLValidator(allowed_columns(db, load_semantic_layer()), db).validate(args.sql)
    print("OK" if result.ok else "REJECTED")
    for e in result.errors:
        print(f"  error:   {e}")
    for w in result.warnings:
        print(f"  warning: {w}")
    if result.ok:
        print("\n" + result.sql)
    sys.exit(0 if result.ok else 1)


def _load_program(args):
    from .agents import Text2SQLPipeline, configure_lm
    configure_lm(args.model)
    program = Text2SQLPipeline(args.db)
    if getattr(args, "program", None):
        program.load(args.program)
    return program


def _cmd_ask(args) -> None:
    pred = _load_program(args)(question=args.question)
    if args.trace:
        for step in pred.trace:
            print(f"[{step['agent']}] {step['ms']} ms")
            for k, v in step["output"].items():
                if v not in (None, "", []):
                    print(f"    {k}: {v}")
        print()
    print(pred.answer)
    if pred.sql:
        print("\nSQL used:\n" + pred.sql)


def _cmd_eval(args) -> None:
    from .evaluate import load_golden, run_eval, to_markdown
    program = _load_program(args)
    examples = load_golden(args.golden, args.split)
    report = run_eval(program, examples, program.db_path, args.threads)
    out = Path("evals") / "results"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"report-{stamp}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md = to_markdown(report)
    (out / f"report-{stamp}.md").write_text(md, encoding="utf-8")
    print(md)


def _cmd_optimize(args) -> None:
    import dspy
    from .evaluate import load_golden, make_metric
    program = _load_program(args)
    trainset = load_golden(args.golden, "train")
    optimizer = dspy.BootstrapFewShot(metric=make_metric(program.db_path),
                                      max_bootstrapped_demos=args.demos, max_labeled_demos=0)
    compiled = optimizer.compile(program, trainset=trainset)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    compiled.save(args.out)
    print(f"Optimised program saved to {args.out}. Evaluate it with: t2s eval --split dev --program {args.out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="t2s", description="Governed multi-agent Text2SQL demo")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="path to the SQLite database")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="(re)build the synthetic database").set_defaults(func=_cmd_init_db)
    sub.add_parser("schema", help="print the schema context the agents see").set_defaults(func=_cmd_schema)

    p = sub.add_parser("validate", help="run the SQL guardrails on a query (no LLM needed)")
    p.add_argument("sql")
    p.set_defaults(func=_cmd_validate)

    for name, func, helptext in [("ask", _cmd_ask, "answer a question"),
                                 ("eval", _cmd_eval, "run the golden evaluation set"),
                                 ("optimize", _cmd_optimize, "optimise prompts with DSPy BootstrapFewShot")]:
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--model", help="LiteLLM model string; defaults to $T2S_MODEL")
        p.add_argument("--golden", default="evals/golden.jsonl")
        if name == "ask":
            p.add_argument("question")
            p.add_argument("--trace", action="store_true", help="print every agent step")
            p.add_argument("--program", help="load an optimised program (JSON)")
        if name == "eval":
            p.add_argument("--split", choices=["train", "dev"], help="evaluate one split only")
            p.add_argument("--threads", type=int, default=4)
            p.add_argument("--program", help="load an optimised program (JSON)")
        if name == "optimize":
            p.add_argument("--demos", type=int, default=4)
            p.add_argument("--out", default="artifacts/optimized_pipeline.json")
        p.set_defaults(func=func)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
