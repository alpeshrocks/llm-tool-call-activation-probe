"""Command line entry point."""

import argparse
import sys
import time
from pathlib import Path

from toolmri.analysis import analyse
from toolmri.backends.base import POSITIONS, FloatArray
from toolmri.backends.registry import load_backend
from toolmri.capture import (
    free_path,
    load_capture,
    load_request_only,
    raw_path,
    run_capture,
    run_free,
    run_request_only,
)
from toolmri.dataset import CATALOGS, load_catalog
from toolmri.demo import demo
from toolmri.freeze import freeze
from toolmri.report import RUNS, TWINS, write_report
from toolmri.scan_page import build
from toolmri.steer_summary import write_summary
from toolmri.steering import run_steering

UNFINISHED = 3

# (step, catalog, rows per wording or requests per tool pair)
Step = tuple[str, str, int]
GPT_PLAN: list[Step] = [("capture", "home12", 8)]
GPT_FULL_PLAN: list[Step] = [
    *GPT_PLAN,
    ("steer", "home12", 4),
    ("capture", "support12", 8),
    ("request-only", "home12", 8),
    ("free", "home12", 1),
]
QWEN_PLAN: list[Step] = [
    ("capture", "support12", 8),
    ("request-only", "support12", 8),
    ("free", "support12", 1),
    ("steer", "support12", 2),
    ("capture", "home12", 4),
    ("request-only", "home12", 4),
]
# About three times slower per request, so fewer rows of every wording. Set before any result.
QWEN_LARGE_PLAN: list[Step] = [
    ("capture", "support12", 4),
    ("request-only", "support12", 4),
    ("free", "support12", 1),
    ("steer", "support12", 1),
    ("capture", "home12", 2),
    ("request-only", "home12", 2),
]


CAPTURES = {"capture": run_capture, "request-only": run_request_only, "free": run_free}


def plan_for(model: str) -> list[Step]:
    if model == "gpt-full":
        return GPT_FULL_PLAN
    if model.startswith("gpt-"):
        return GPT_PLAN
    return QWEN_LARGE_PLAN if "1.5b" in model else QWEN_PLAN


def run_plans(models: list[str], path: Path | None, max_minutes: float) -> bool:
    """Every step of every model, skipping what is finished, until the time is up."""
    deadline = time.monotonic() + 60 * max_minutes
    for model in models:
        backend = load_backend(model, path)
        for step, catalog, amount in plan_for(model):
            left = deadline - time.monotonic()
            if step == "steer":
                done = run_steering(backend, load_capture(model, catalog), amount, left)
            else:
                done = CAPTURES[step](backend, load_catalog(catalog), amount, left)
            print(f"{model} {step} {catalog}: {'done' if done else 'not finished'}", flush=True)
            if not done:
                return False
    return True


def never_trained_states() -> dict[str, FloatArray]:
    """States just before the name from the random-weight copies of the scratch GPT."""
    names = [m for m in TWINS if m.startswith("gpt-random") and raw_path(m, "home12").exists()]
    return {m: load_capture(m, "home12").states[:, POSITIONS.index("name")] for m in names}


def analyse_all() -> None:
    """Every finished capture. Needs the cached hidden states, not the models."""
    wanted = [(m, c) for m, c, _ in RUNS] + [(m, "home12") for m in TWINS]
    for model, catalog in wanted:
        if raw_path(model, catalog).exists():
            capture = load_capture(model, catalog)
            twins = never_trained_states() if (model, catalog) == ("gpt-full", "home12") else None
            analyse(capture, load_request_only(capture), free_path(model, catalog), twins)
            print(f"{model} {catalog}: analysed", flush=True)


def report_all() -> None:
    """Tables and page from stored rows only. Works on a fresh clone."""
    for model, catalog, _ in RUNS:
        write_summary(model, catalog)
    print(write_report())
    print(build())


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="toolmri", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze", help="write the dataset and record its hash")
    commands.add_parser("analyse", help="turn cached hidden states into result files")
    commands.add_parser("report", help="rebuild the tables and the scan page from result files")
    commands.add_parser("demo", help="offline walk-through of the gate")
    everything = commands.add_parser("run", help="every model step; run again to continue")
    everything.add_argument("--models", nargs="+", required=True)
    everything.add_argument("--path", type=Path, help="folder of an MLX model")
    everything.add_argument("--max-minutes", type=float, default=7.0)
    for name, text in (
        ("capture", "run a model once and store its hidden states"),
        ("steer", "push the model from one tool to another"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--model", required=True)
        command.add_argument("--path", type=Path, help="folder of an MLX model")
        command.add_argument("--catalog", choices=CATALOGS, required=True)
        command.add_argument("--max-minutes", type=float, default=7.0)
        if name == "capture":
            command.add_argument("--rows", type=int, default=8, help="rows per wording")
        else:
            command.add_argument("--per-pair", type=int, default=4, help="requests per tool pair")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "freeze":
        print(freeze())
        return 0
    if args.command == "analyse":
        analyse_all()
        return 0
    if args.command == "report":
        report_all()
        return 0
    if args.command == "demo":
        for line in demo():
            print(line)
        return 0
    if args.command == "run":
        finished = run_plans(args.models, args.path, args.max_minutes)
        print("all done" if finished else "time is up; run the same command again to continue")
        return 0 if finished else UNFINISHED
    backend = load_backend(args.model, args.path)
    seconds = args.max_minutes * 60
    if args.command == "capture":
        done = run_capture(backend, load_catalog(args.catalog), args.rows, seconds)
    else:
        capture = load_capture(args.model, args.catalog)
        done = run_steering(backend, capture, args.per_pair, seconds)
    print("done" if done else "time is up; run the same command again to continue")
    return 0 if done else UNFINISHED


if __name__ == "__main__":
    sys.exit(main())
