#!/usr/bin/env python3
"""Table II accuracy reproduction entry point."""
import argparse
from pathlib import Path

from protocol import MODELS


def parser():
    args = argparse.ArgumentParser(description=__doc__)
    commands = args.add_subparsers(dest="command", required=True)
    assets = commands.add_parser("assets", help="Validate pinned model and dataset files")
    assets.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    assets.add_argument("--download", action="store_true", help="Fetch missing pinned Hugging Face snapshots")
    prepare = commands.add_parser("prepare", help="Prepare a new full, sampled or smoke run")
    prepare.add_argument("--run", type=Path, required=True)
    prepare.add_argument("--profile", choices=("full", "sampled", "smoke"), default="full")
    prepare.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    prepare.add_argument("--smoke-id", type=int, default=0, help="Qasper example for the smoke profile")
    for name in ("worker", "score"):
        action = commands.add_parser(name)
        action.add_argument("--run", type=Path, required=True)
        action.add_argument("--scope", choices=("longchat", "gqa"), required=True)
        if name == "worker":
            action.add_argument("--model", choices=MODELS, help="Process shards for one model")
            action.add_argument("--shard-index", type=int, default=0, help="Zero-based worker index")
            action.add_argument("--shard-count", type=int, default=1, help="Number of workers sharing the run")
    commands.add_parser("status").add_argument("--run", type=Path, required=True)
    table = commands.add_parser("table", help="Generate CSV, Markdown and LaTeX from new predictions")
    table.add_argument("--run", type=Path, required=True)
    table.add_argument("--verify-reference", action="store_true", help="Exit nonzero on reference differences")
    commands.add_parser("reference", help="Render the archived reference without running inference").add_argument(
        "--out", type=Path, required=True)
    return args


def main():
    commands = parser()
    args = commands.parse_args()
    if args.command == "assets":
        from prepare import asset_paths
        from protocol import factor_root
        asset_paths(args.models, args.download)
        for model in args.models:
            if model != "longchat":
                factor_root(model)
    elif args.command == "prepare":
        from prepare import build_run
        build_run(args.run.resolve(), tuple(dict.fromkeys(args.models)), args.profile, args.smoke_id)
    elif args.command == "worker":
        from runtime import run_worker
        if not 0 <= args.shard_index < args.shard_count:
            commands.error("--shard-index must be in [0, --shard-count)")
        run_worker(args.run.resolve(), args.scope, args.model, args.shard_index, args.shard_count)
    elif args.command == "score":
        from report import score_scope
        score_scope(args.run.resolve(), args.scope)
    elif args.command == "status":
        from report import status
        status(args.run.resolve())
    elif args.command == "table":
        from report import collect_table
        collect_table(args.run.resolve(), args.verify_reference)
    elif args.command == "reference":
        from report import reference_table
        reference_table(args.out.resolve())


if __name__ == "__main__":
    main()
