from __future__ import annotations

import argparse
import json
import sys

from twolane.catalog import catalog_stats, search_catalog
from twolane.evaluate import evaluate_popularity, evaluate_ranked, evaluate_two_tower
from twolane.pipeline import train_all
from twolane.prepare import load_processed, prepare


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="twolane",
        description="Two-tower recommender: prepare, train, evaluate, serve.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prepare_p = sub.add_parser("prepare", help="Load data and write a time-based split.")
    prepare_p.add_argument("--source", choices=["sample", "movielens"], default="sample")

    catalog_p = sub.add_parser("catalog", help="Print catalog stats from the prepared split.")
    catalog_p.add_argument("--query", default="")
    catalog_p.add_argument("--genre", default="")
    catalog_p.add_argument("--limit", type=int, default=8)

    train_p = sub.add_parser("train", help="Train the two-tower model and ranker.")
    train_p.add_argument("--source", choices=["sample", "movielens"], default="sample")

    eval_p = sub.add_parser("evaluate", help="Score a model on the held-out split.")
    eval_p.add_argument(
        "--model",
        choices=["popularity", "two-tower", "ranked", "all"],
        default="ranked",
    )
    eval_p.add_argument("-k", type=int, default=10)

    beyond_p = sub.add_parser("beyond-accuracy", help="Measure coverage, diversity, and popularity bias.")
    beyond_p.add_argument("-k", type=int, default=10)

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

    if args.command == "catalog":
        tables = load_processed()
        stats = catalog_stats(tables["users"], tables["items"], tables["train"])
        page = search_catalog(
            tables["items"],
            query=args.query,
            genre=args.genre,
            limit=args.limit,
        )
        print(json.dumps({"stats": stats, "page": page}, indent=2))
        return 0

    if args.command == "train":
        summary = train_all(source=args.source)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "evaluate":
        if args.model == "all":
            metrics = {
                "popularity": evaluate_popularity(k=args.k),
                "two-tower": evaluate_two_tower(k=args.k),
                "ranked": evaluate_ranked(k=args.k),
            }
        elif args.model == "popularity":
            metrics = evaluate_popularity(k=args.k)
        elif args.model == "two-tower":
            metrics = evaluate_two_tower(k=args.k)
        else:
            metrics = evaluate_ranked(k=args.k)
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "beyond-accuracy":
        from twolane.service import RecommenderService

        print(json.dumps(RecommenderService().beyond_accuracy(args.k), indent=2))
        return 0

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print("uvicorn is required to serve.", file=sys.stderr)
            return 2
        uvicorn.run("twolane.serve:app", host=args.host, port=args.port, reload=False)
        return 0

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
