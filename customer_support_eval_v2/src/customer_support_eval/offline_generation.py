from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import load_dataset
from .generation_eval import (
    DAILY_QUOTA_EXHAUSTED,
    GENERATION_METRICS,
    evaluate_generation_with_deepeval,
)
from .runner import (
    _atomic_write_json,
    _build_summary,
    _dataset_sha256,
    _ordered_values,
    _persist_run_state,
    _write_case_csv,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_metric_complete(result: Any) -> bool:
    return (
        isinstance(result, dict)
        and result.get("status", "completed") == "completed"
        and result.get("score") is not None
    )


def run_offline_generation_evaluation(
    dataset_path: str | Path,
    output_dir: str | Path,
    run_id: str,
    case_delay_seconds: float | None = None,
    metric_delay_seconds: float | None = None,
) -> dict[str, Any]:
    """Score saved normal-case answers without re-running Supabase or n8n.

    Successful metric results are retained. Only missing/failed metrics are
    retried on a subsequent invocation, and the checkpoint is saved after each
    case so judge/API interruptions do not discard previous scores.
    """
    dataset_path = Path(dataset_path)
    output_dir = Path(output_dir)
    checkpoint_path = output_dir / f"run_{run_id}_checkpoint.json"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Execution checkpoint not found: {checkpoint_path}")

    dataset = load_dataset(dataset_path)
    dataset_hash = _dataset_sha256(dataset_path)
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    if checkpoint.get("run_id") != run_id:
        raise ValueError("Checkpoint run_id does not match the requested run_id.")
    if checkpoint.get("dataset_sha256") != dataset_hash:
        raise ValueError(
            "Dataset hash differs from the live execution checkpoint. "
            "Offline evaluation is blocked to preserve benchmark reproducibility."
        )

    if case_delay_seconds is None:
        case_delay_seconds = float(os.getenv("EVAL_GENERATION_CASE_DELAY_SECONDS", "30"))
    if metric_delay_seconds is None:
        metric_delay_seconds = float(os.getenv("EVAL_JUDGE_METRIC_DELAY_SECONDS", "3"))
    if case_delay_seconds < 0 or metric_delay_seconds < 0:
        raise ValueError("Generation scoring delays cannot be negative.")

    selected_test_ids: list[str] = checkpoint["selected_test_ids"]
    case_by_id = {case["test_id"]: case for case in dataset["cases"]}
    unknown_ids = set(selected_test_ids) - set(case_by_id)
    if unknown_ids:
        raise ValueError(f"Checkpoint contains test IDs absent from dataset: {sorted(unknown_ids)}")

    raw_results_by_id: dict[str, dict[str, Any]] = checkpoint.get("raw_results_by_id", {})
    case_scores_by_id: dict[str, dict[str, Any]] = checkpoint.get("case_scores_by_id", {})
    execution_attempts: list[dict[str, Any]] = checkpoint.get("execution_attempts", [])
    run_meta: dict[str, Any] = checkpoint["run"]

    selected_normal_ids = [
        test_id for test_id in selected_test_ids
        if case_by_id[test_id].get("scenario") == "normal_answerable"
    ]
    eligible_normal_ids = [
        test_id for test_id in selected_normal_ids
        if raw_results_by_id.get(test_id, {}).get("status") == "completed"
        and (raw_results_by_id.get(test_id, {}).get("raw") or {}).get("ai_response")
    ]

    print(
        f"Offline generation evaluation for run {run_id}: "
        f"{len(eligible_normal_ids)}/{len(selected_normal_ids)} normal cases have saved AI responses."
    )

    processed = 0
    daily_quota_exhausted = False
    for index, test_id in enumerate(selected_normal_ids, start=1):
        if daily_quota_exhausted:
            print(
                f"Daily judge quota exhausted: stopping before case {index}/{len(selected_normal_ids)}. "
                "Remaining cases are deferred; rerun this run_id after the quota replenishes."
            )
            break

        case = case_by_id[test_id]
        raw_result = raw_results_by_id.get(test_id)
        score = case_scores_by_id.get(test_id)

        if not raw_result or raw_result.get("status") != "completed":
            print(f"[{index}/{len(selected_normal_ids)}] {test_id}: skipped (execution not completed).")
            continue
        raw = raw_result.get("raw") or {}
        actual_answer = raw.get("ai_response")
        if not actual_answer:
            print(f"[{index}/{len(selected_normal_ids)}] {test_id}: skipped (no saved AI response).")
            continue
        if not score or score.get("score_status") != "completed":
            print(f"[{index}/{len(selected_normal_ids)}] {test_id}: skipped (deterministic score unavailable).")
            continue

        # "generation" may be absent or saved as null by the live run.
        existing_generation = score.get("generation") or {}
        score["generation"] = existing_generation
        metrics_to_run = [
            name for name in GENERATION_METRICS
            if not _is_metric_complete(existing_generation.get(name))
        ]
        if not metrics_to_run:
            score["generation_status"] = "completed"
            print(f"[{index}/{len(selected_normal_ids)}] {test_id}: all six metrics already saved; skipping.")
            continue

        gold = case.get("generation_expected", {}).get("reference_answer")
        if not isinstance(gold, str) or not gold.strip():
            score["generation_status"] = "error"
            score["generation_error"] = "Missing generation_expected.reference_answer."
            print(f"[{index}/{len(selected_normal_ids)}] {test_id}: missing reference answer.")
        else:
            contexts = [
                item["content"]
                for item in raw.get("retrieved_chunks", [])
                if isinstance(item.get("content"), str) and item["content"].strip()
            ]
            print(
                f"[{index}/{len(selected_normal_ids)}] Scoring {test_id}: "
                f"{', '.join(metrics_to_run)}"
            )
            new_results = evaluate_generation_with_deepeval(
                question=case["message"],
                actual_answer=actual_answer,
                reference_answer=gold,
                retrieval_context=contexts,
                model=os.getenv("DEEPEVAL_MODEL") or None,
                metrics_to_run=metrics_to_run,
                metric_delay_seconds=metric_delay_seconds,
            )
            if any(
                result.get("status") == "deferred"
                and result.get("error_type") == DAILY_QUOTA_EXHAUSTED
                for result in new_results.values()
            ):
                daily_quota_exhausted = True
            existing_generation.update(new_results)
            score["generation_status"] = (
                "completed"
                if all(_is_metric_complete(existing_generation.get(name)) for name in GENERATION_METRICS)
                else "partial"
            )
            score["generation_errors"] = {
                name: result.get("error")
                for name, result in existing_generation.items()
                if isinstance(result, dict) and result.get("status") == "error"
            }

        processed += 1
        # Persist immediately after each answer's judge results.
        _persist_run_state(
            output_dir,
            run_id,
            run_meta,
            dataset_hash,
            selected_test_ids,
            raw_results_by_id,
            case_scores_by_id,
            execution_attempts,
            state=checkpoint.get("state", "completed"),
        )

        if case_delay_seconds and index < len(selected_normal_ids) and not daily_quota_exhausted:
            time.sleep(case_delay_seconds)

    ordered_raw = _ordered_values(selected_test_ids, raw_results_by_id)
    ordered_scores = _ordered_values(selected_test_ids, case_scores_by_id)
    run_meta["generation_scoring_finished_at"] = _utc_now()
    summary = _build_summary(
        ordered_scores,
        ordered_raw,
        run_meta,
        selected_case_count=len(selected_test_ids),
        execution_attempts=execution_attempts,
    )

    completed_generation_cases = sum(
        score.get("scenario") == "normal_answerable"
        and score.get("generation_status") == "completed"
        for score in ordered_scores
    )
    expected_normal_cases = len(selected_normal_ids)
    summary["generation_evaluation"] = {
        "status": (
            "completed"
            if completed_generation_cases == expected_normal_cases
            else "partial"
        ),
        "expected_normal_cases": expected_normal_cases,
        "eligible_normal_cases_with_response": len(eligible_normal_ids),
        "fully_scored_normal_cases": completed_generation_cases,
        "metric_results": summary.get("generation", {}),
        "processed_cases_this_invocation": processed,
    }

    full = {
        "summary": summary,
        "case_scores": ordered_scores,
        "raw_results": ordered_raw,
        "execution_attempts": execution_attempts,
    }
    _persist_run_state(
        output_dir,
        run_id,
        run_meta,
        dataset_hash,
        selected_test_ids,
        raw_results_by_id,
        case_scores_by_id,
        execution_attempts,
        state=checkpoint.get("state", "completed"),
    )
    _atomic_write_json(output_dir / f"run_{run_id}.json", full)
    _atomic_write_json(output_dir / "latest_summary.json", summary)
    _write_case_csv(output_dir / "latest_case_results.csv", ordered_scores, ordered_raw)

    print(json.dumps(summary["generation_evaluation"], ensure_ascii=False, indent=2))
    return summary