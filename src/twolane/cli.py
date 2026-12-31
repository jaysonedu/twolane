from __future__ import annotations

import argparse
import json
import sys

from twolane.evaluate import evaluate_popularity
from twolane.prepare import prepare


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="twolane",
        description="Two-tower recommender: prepare, train, evaluate, serve.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prepare_p = sub.add_parser("prepare", help="Load data and write a time-based split.")
    prepare_p.add_argument("--source", choices=["sample", "movielens"], default="sample")

    train_p = sub.add_parser("train", help="Train the two-tower model and ranker.")
    train_p.add_argument("--source", choices=["sample", "movielens"], default="sample")

    eval_p = sub.add_parser("evaluate", help="Score a model on the held-out split.")
    eval_p.add_argument("--model", choices=["popularity", "two-tower", "ranked"], default="popularity")
    eval_p.add_argument("-k", type=int, default=10)

    serve_p = sub.add_parser("serve", help="Start the FastAPI recommendation service.")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "prepare":
        summary = prepare(source=args.source)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "evaluate":
        if args.model != "popularity":
            print("two-tower and ranked evaluation land with the model PRs.", file=sys.stderr)
            return 2
        metrics = evaluate_popularity(k=args.k)
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command in {"train", "serve"}:
        print(f"{args.command} is not available until the model and serving PRs land.", file=sys.stderr)
        return 2

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
