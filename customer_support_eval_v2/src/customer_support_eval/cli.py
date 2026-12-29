from __future__ import annotations

import argparse
import json

from .dataset import load_dataset, dataset_summary
from .runner import run_live


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluation harness for the omnichannel customer-support agent."
    )
    parser.add_argument(
        "--dataset",
        default="datasets/customer_support_eval_dataset_v2.json",
        help="Path to the immutable golden dataset JSON file.",
    )

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "validate",
        help="Validate dataset structure and gold chunk IDs without connecting to Supabase.",
    )

    run = sub.add_parser(
        "run",
        help="Run or resume live tests against the configured staging Supabase project.",
    )
    run.add_argument("--output-dir", default="reports")
    run.add_argument("--test-ids", default="", help="Comma-separated IDs, e.g. N01,F01,F21.")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--run-id", default=None, help="Stable benchmark run ID. Required when using --resume.")
    run.add_argument("--resume", action="store_true", help="Resume an existing execution checkpoint.")
    run.add_argument("--delay-seconds", type=float, default=None, help="Delay between live cases.")
    run.add_argument("--batch-size", type=int, default=10, help="Progress/checkpoint logging interval.")

    generation = sub.add_parser(
        "score-generation",
        help="Run/resume offline DeepEval scoring from a completed live execution checkpoint.",
    )
    generation.add_argument("--output-dir", default="reports")
    generation.add_argument("--run-id", required=True, help="Existing live benchmark run ID.")
    generation.add_argument(
        "--case-delay-seconds",
        type=float,
        default=None,
        help="Delay between normal cases (default: EVAL_GENERATION_CASE_DELAY_SECONDS or 30).",
    )
    generation.add_argument(
        "--metric-delay-seconds",
        type=float,
        default=None,
        help="Delay between judge metrics (default: EVAL_JUDGE_METRIC_DELAY_SECONDS or 3).",
    )

    args = parser.parse_args()
    dataset = load_dataset(args.dataset)

    if args.command == "validate":
        print(json.dumps(dataset_summary(dataset), ensure_ascii=False, indent=2))
        return

    if args.command == "run":
        test_ids = [item.strip() for item in args.test_ids.split(",") if item.strip()] or None
        run_live(
            args.dataset,
            args.output_dir,
            test_ids=test_ids,
            limit=args.limit,
            run_id=args.run_id,
            resume=args.resume,
            delay_seconds=args.delay_seconds,
            batch_size=args.batch_size,
        )
        return

    if args.command == "score-generation":
        from .offline_generation import run_offline_generation_evaluation

        run_offline_generation_evaluation(
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            run_id=args.run_id,
            case_delay_seconds=args.case_delay_seconds,
            metric_delay_seconds=args.metric_delay_seconds,
        )


if __name__ == "__main__":
    main()
