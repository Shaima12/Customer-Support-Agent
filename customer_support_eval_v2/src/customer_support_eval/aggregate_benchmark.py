
#!/usr/bin/env python3
"""
Aggregate a customer-support AI benchmark from per-case JSONL run artifacts.

Expected project layout:
  datasets/customer_support_eval_dataset_v2.json
  reports/<run-id>_case_results.jsonl
  reports/<run-id>.json                 (optional run summary)

Outputs:
  reports/final/final_benchmark.json
  reports/final/final_case_results.csv
  reports/final/final_benchmark_report.md

The script uses only the Python standard library. It does not call LLM judges.
Offline generation scores must already be persisted in each case's case_score.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENERATION_METRICS = (
    "faithfulness",
    "answer_correctness",
    "answer_completeness",
    "answer_relevancy",
    "contextual_precision",
    "contextual_recall",
)

CLASSIFICATION_FIELDS = ("language", "intent", "queue", "sentiment")
NORMAL_SCENARIO = "normal_answerable"

# All three failure scenarios use the same ticket pass/fail contract.
FAILURE_SCENARIOS = (
    "angry_customer_escalation",
    "out_of_scope_low_rag_confidence",
    "order_not_found",
)

TIMEOUT_STATUSES = {
    "timeout",
    "timed_out",
    "execution_timeout",
    "execution_timed_out",
}


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}:{line_no}: {exc}"
                ) from exc

            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected a JSON object in {path}:{line_no}"
                )

            rows.append(value)

    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    return result if math.isfinite(result) else None


def get_case_score(record: dict[str, Any]) -> dict[str, Any]:
    return record.get("case_score") or record.get("case_scores") or {}


def get_raw_execution(record: dict[str, Any]) -> dict[str, Any]:
    return record.get("raw_result") or record.get("raw_execution") or {}


def get_raw_payload(record: dict[str, Any]) -> dict[str, Any]:
    execution = get_raw_execution(record)
    return execution.get("raw") or {}


def normalize_status(value: Any) -> str:
    if value is None:
        return "unknown"

    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def get_execution_status(record: dict[str, Any]) -> str:
    score = get_case_score(record)
    execution = get_raw_execution(record)

    return normalize_status(
        score.get("execution_status")
        or execution.get("status")
        or record.get("execution_status")
        or record.get("status")
        or "unknown"
    )


def is_timeout_status(status: Any) -> bool:
    normalized = normalize_status(status)

    if normalized in TIMEOUT_STATUSES:
        return True

    return "timeout" in normalized or "timed_out" in normalized


def is_completed_execution(record: dict[str, Any]) -> bool:
    status = get_execution_status(record)
    execution = get_raw_execution(record)

    if is_timeout_status(status):
        return False

    return status == "completed" or execution.get("completed") is True


def truthy_completed(record: dict[str, Any]) -> bool:
    return is_completed_execution(record)


def timestamp_key(record: dict[str, Any]) -> str:
    raw = get_raw_execution(record)

    return str(
        raw.get("finished_at")
        or raw.get("started_at")
        or record.get("finished_at")
        or record.get("started_at")
        or record.get("run_id")
        or ""
    )


def actual_classification(record: dict[str, Any], field: str) -> Any:
    score = get_case_score(record)
    scored = (score.get("classification") or {}).get(field) or {}

    if "actual" in scored:
        return scored.get("actual")

    payload = get_raw_payload(record)

    return (payload.get("classification_actual") or {}).get(field)


def expected_classification(case: dict[str, Any], field: str) -> Any:
    return (case.get("classification_expected") or {}).get(field)


def normalize_label(value: Any) -> str:
    if value is None or str(value).strip() == "":
        return "<NULL>"

    return str(value).strip()


def classification_report(
    pairs: list[tuple[Any, Any]]
) -> dict[str, Any]:
    """Pairs are (expected, actual). Macro-F1 includes labels present in either side."""

    labels = sorted(
        {normalize_label(a) for a, _ in pairs}
        | {normalize_label(b) for _, b in pairs}
    )

    matrix: dict[str, dict[str, int]] = {
        label: {pred: 0 for pred in labels}
        for label in labels
    }

    for expected, actual in pairs:
        matrix[normalize_label(expected)][normalize_label(actual)] += 1

    per_class: dict[str, Any] = {}
    f1_values: list[float] = []
    correct = 0

    for expected, actual in pairs:
        correct += normalize_label(expected) == normalize_label(actual)

    for label in labels:
        tp = matrix[label][label]
        fp = sum(
            matrix[other][label]
            for other in labels
            if other != label
        )
        fn = sum(
            matrix[label][other]
            for other in labels
            if other != label
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        support = sum(matrix[label].values())

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

        f1_values.append(f1)

    return {
        "count": len(pairs),
        "accuracy": correct / len(pairs) if pairs else None,
        "macro_f1": statistics.mean(f1_values) if f1_values else None,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def mean_of(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolated percentile."""

    if not values:
        return None

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    return (
        ordered[lower]
        + (ordered[upper] - ordered[lower]) * (position - lower)
    )


def retrieval_scores(
    case: dict[str, Any],
    record: dict[str, Any],
    k: int = 3,
) -> dict[str, float | int | None]:

    expected = case.get("retrieval_expected") or {}
    gold_items = expected.get("gold_relevant_chunks") or []

    gold: dict[str, int] = {}

    for item in gold_items:
        chunk_id = item.get("chunk_id")

        if chunk_id:
            gold[str(chunk_id)] = max(
                int(item.get("relevance_grade") or 1),
                1,
            )

    payload = get_raw_payload(record)
    chunks = payload.get("retrieved_chunks") or []

    retrieved: list[str] = []

    for item in sorted(
        chunks,
        key=lambda x: x.get("rank", 10**9),
    ):
        chunk_id = item.get("chunk_id")

        if chunk_id and str(chunk_id) not in retrieved:
            retrieved.append(str(chunk_id))

    if not gold:
        return {
            "precision_at_3": None,
            "recall_at_3": None,
            "hit_at_3": None,
            "mrr_at_3": None,
            "ndcg_at_3": None,
            "gold_count": 0,
            "retrieved_count": len(retrieved),
        }

    top = retrieved[:k]

    relevant_ranks = [
        i + 1
        for i, chunk_id in enumerate(top)
        if chunk_id in gold
    ]

    hits = len(relevant_ranks)
    precision = hits / k
    recall = hits / len(gold)

    reciprocal_rank = (
        1 / relevant_ranks[0]
        if relevant_ranks
        else 0.0
    )

    gains = [
        (2 ** gold[chunk_id]) - 1 if chunk_id in gold else 0
        for chunk_id in top
    ]

    dcg = sum(
        gain / math.log2(rank + 1)
        for rank, gain in enumerate(gains, 1)
    )

    ideal_gains = sorted(
        ((2 ** grade) - 1 for grade in gold.values()),
        reverse=True,
    )[:k]

    idcg = sum(
        gain / math.log2(rank + 1)
        for rank, gain in enumerate(ideal_gains, 1)
    )

    ndcg = dcg / idcg if idcg else 0.0

    return {
        "precision_at_3": precision,
        "recall_at_3": recall,
        "hit_at_3": 1.0 if hits else 0.0,
        "mrr_at_3": reciprocal_rank,
        "ndcg_at_3": ndcg,
        "gold_count": len(gold),
        "retrieved_count": len(retrieved),
    }


def ticket_data(
    record: dict[str, Any]
) -> tuple[int | None, list[str]]:

    payload = get_raw_payload(record)
    tickets = payload.get("tickets")

    if tickets is None:
        actual = (get_case_score(record).get("actual") or {})
        ids = actual.get("ticket_ids")
        reasons = actual.get("ticket_reasons")

        if ids is None:
            return None, list(reasons or [])

        return len(ids), list(reasons or [])

    reasons: list[str] = []

    for ticket in tickets:
        reason = ticket.get("reason") or ticket.get("ticket_reason")

        if reason is not None:
            reasons.append(str(reason))

    return len(tickets), reasons


def discover_case_files(
    reports_dir: Path,
    output_dir: Path,
) -> list[Path]:

    files = []

    for path in reports_dir.rglob("*_case_results.jsonl"):
        try:
            path.relative_to(output_dir)
            continue
        except ValueError:
            pass

        files.append(path)

    return sorted(files)


def load_run_metadata(
    reports_dir: Path,
    output_dir: Path,
) -> list[dict[str, Any]]:

    metadata = []

    for path in reports_dir.rglob("*.json"):
        try:
            path.relative_to(output_dir)
            continue
        except ValueError:
            pass

        try:
            data = read_json(path)
        except Exception:
            continue

        summary = data.get("summary") if isinstance(data, dict) else None
        run = (summary or {}).get("run") if isinstance(summary, dict) else None

        if isinstance(run, dict) and run.get("run_id"):
            metadata.append({
                "path": str(path),
                "run_id": run.get("run_id"),
                "dataset_version": run.get("dataset_version"),
                "dataset_sha256": run.get("dataset_sha256"),
                "selected_test_ids": run.get("selected_test_ids") or [],
                "environment": run.get("environment"),
            })

    return metadata


def load_records(
    case_files: list[Path],
) -> tuple[list[dict[str, Any]], list[str]]:

    records: list[dict[str, Any]] = []
    errors: list[str] = []

    for path in case_files:
        try:
            rows = read_jsonl(path)

            for row in rows:
                if not (
                    row.get("test_id")
                    or get_case_score(row).get("test_id")
                ):
                    errors.append(
                        f"{path}: record without test_id was ignored"
                    )

                row["_source_file"] = str(path)
                records.append(row)

        except Exception as exc:
            errors.append(f"{path}: {exc}")

    return records, errors


def build_case_lookup(
    dataset: dict[str, Any],
) -> dict[str, dict[str, Any]]:

    cases = dataset.get("cases")

    if not isinstance(cases, list):
        raise ValueError(
            "Dataset must contain a top-level 'cases' array."
        )

    lookup: dict[str, dict[str, Any]] = {}

    for case in cases:
        test_id = str(case.get("test_id", "")).strip()

        if not test_id:
            raise ValueError("A dataset case is missing test_id.")

        if test_id in lookup:
            raise ValueError(
                f"Duplicate test_id in dataset: {test_id}"
            )

        lookup[test_id] = case

    return lookup


SELECTION_RULE = (
    "Latest completed attempt with collected results; if a case has none, "
    "its latest attempt. All attempts are counted and the input files "
    "are not modified."
)


def has_valid_results(record: dict[str, Any]) -> bool:
    """True for a completed execution whose classification and tickets were collected."""

    payload = get_raw_payload(record)

    return (
        is_completed_execution(record)
        and isinstance(payload.get("classification_actual"), dict)
        and isinstance(payload.get("tickets"), list)
    )


def select_latest_records(
    records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for record in records:
        test_id = (
            record.get("test_id")
            or get_case_score(record).get("test_id")
        )

        if test_id:
            grouped[str(test_id)].append(record)

    selected: dict[str, dict[str, Any]] = {}
    duplicate_counts: dict[str, int] = {}

    for test_id, attempts in grouped.items():
        ordered = sorted(attempts, key=timestamp_key)

        valid = [
            attempt
            for attempt in ordered
            if has_valid_results(attempt)
        ]

        selected[test_id] = (valid or ordered)[-1]

        if len(attempts) > 1:
            duplicate_counts[test_id] = len(attempts)

    return selected, duplicate_counts


def new_failure_bucket() -> dict[str, int]:
    return {
        "eligible": 0,
        "evaluated": 0,
        "outcome_evaluated": 0,
        "passed": 0,
        "failed": 0,
        "timed_out": 0,
        "not_evaluated": 0,
    }


def failure_reason_passes(
    actual_ticket_count: int | None,
    actual_reasons: list[str],
    reason_exact: Any,
    reason_assertion: Any,
) -> bool:

    if actual_ticket_count != 1:
        return False

    if isinstance(reason_exact, str) and reason_exact:
        return actual_reasons == [reason_exact]

    if reason_assertion == "non_empty":
        return (
            len(actual_reasons) == 1
            and bool(actual_reasons[0].strip())
        )

    return False


def aggregate(
    dataset: dict[str, Any],
    selected: dict[str, dict[str, Any]],
    dataset_hash: str,
    metadata: list[dict[str, Any]],
    input_errors: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:

    cases = build_case_lookup(dataset)

    expected_ids = set(cases)
    observed_ids = set(selected)

    missing_ids = sorted(expected_ids - observed_ids)
    unexpected_ids = sorted(observed_ids - expected_ids)
    extra_ids = sorted(unexpected_ids)

    classification_pairs: dict[str, list[tuple[Any, Any]]] = {
        field: []
        for field in CLASSIFICATION_FIELDS
    }

    order_ref_pairs: list[tuple[Any, Any]] = []

    retrieval_by_complexity: dict[
        str, dict[str, list[float]]
    ] = defaultdict(lambda: defaultdict(list))

    retrieval_global: dict[str, list[float]] = defaultdict(list)

    generation_values: dict[str, list[float]] = defaultdict(list)
    generation_failed: Counter[str] = Counter()

    generation_expected_cases = sum(
        case.get("scenario") == NORMAL_SCENARIO
        for case in cases.values()
    )

    generation_fully_scored_cases = 0

    ticket_tp = ticket_fp = ticket_fn = ticket_tn = 0
    ticket_count_evaluated = ticket_count_correct = 0
    reason_evaluated = reason_correct = 0

    # One failure-handling metric across all failure cases.
    failure_eval = 0
    failure_pass = 0
    failure_timeout = 0
    failure_workflow_failed = 0
    failure_not_evaluated = 0

    failure_by_scenario: dict[
        str, dict[str, int]
    ] = defaultdict(new_failure_bucket)

    for case in cases.values():
        scenario = str(case.get("scenario") or "")

        if scenario in FAILURE_SCENARIOS:
            failure_by_scenario[scenario]["eligible"] += 1

    execution_status_counts: Counter[str] = Counter()
    latencies: list[float] = []
    case_rows: list[dict[str, Any]] = []

    for test_id in sorted(expected_ids):
        case = cases[test_id]
        scenario = str(case.get("scenario") or "")
        record = selected.get(test_id)

        if record is None:
            is_failure_case = scenario in FAILURE_SCENARIOS

            missing_row = {
                "test_id": test_id,
                "scenario": case.get("scenario"),
                "message": case.get("message"),
                "execution_status": "missing",
                "score_status": None,
                "ticket_count_actual": None,
                "ticket_reasons_actual": "",
                "failure_handling_outcome": (
                    "missing_execution"
                    if is_failure_case
                    else "not_applicable"
                ),
                "failure_handling_pass": (
                    False
                    if is_failure_case
                    else None
                ),
            }

            if is_failure_case:
                bucket = failure_by_scenario[scenario]
                bucket["failed"] += 1
                bucket["outcome_evaluated"] += 1

                failure_eval += 1
                failure_not_evaluated += 1

            case_rows.append(missing_row)
            continue

        score = get_case_score(record)
        raw_exec = get_raw_execution(record)

        status = get_execution_status(record)
        execution_status_counts[status] += 1

        completed = is_completed_execution(record)
        timed_out = is_timeout_status(status)

        row: dict[str, Any] = {
            "test_id": test_id,
            "scenario": case.get("scenario"),
            "rag_complexity": case.get("rag_complexity"),
            "message": case.get("message"),
            "run_id": record.get("run_id") or raw_exec.get("run_id"),
            "execution_status": status,
            "score_status": score.get("score_status"),
            "latency_seconds": as_float(
                raw_exec.get("latency_seconds")
            ),
        }

        if completed and row["latency_seconds"] is not None:
            latencies.append(row["latency_seconds"])

        # Classification evaluation.
        for field in CLASSIFICATION_FIELDS:
            expected = expected_classification(case, field)
            actual = actual_classification(record, field)

            row[f"{field}_expected"] = expected
            row[f"{field}_actual"] = actual

            row[f"{field}_correct"] = (
                normalize_label(expected) == normalize_label(actual)
                if completed and actual is not None
                else None
            )

            if completed and actual is not None:
                classification_pairs[field].append(
                    (expected, actual)
                )

        expected_ref = expected_classification(
            case,
            "order_reference",
        )

        actual_ref = actual_classification(
            record,
            "order_reference",
        )

        row["order_reference_expected"] = expected_ref
        row["order_reference_actual"] = actual_ref

        row["order_reference_correct"] = (
            normalize_label(expected_ref) == normalize_label(actual_ref)
            if completed and actual_ref is not None
            else None
        )

        if completed and actual_ref is not None:
            order_ref_pairs.append((expected_ref, actual_ref))

        # Retrieval is evaluated only for normal answerable cases.
        if case.get("scenario") == NORMAL_SCENARIO and completed:
            retrieval = retrieval_scores(case, record)

            for metric, value in retrieval.items():
                row[metric] = value

                if (
                    metric in (
                        "precision_at_3",
                        "recall_at_3",
                        "hit_at_3",
                        "mrr_at_3",
                        "ndcg_at_3",
                    )
                    and value is not None
                ):
                    retrieval_global[metric].append(float(value))

                    retrieval_by_complexity[
                        str(case.get("rag_complexity") or "unknown")
                    ][metric].append(float(value))

        # Offline generation scores: never re-run judges here.
        # Failure cases intentionally do not enter generation evaluation.
        if case.get("scenario") == NORMAL_SCENARIO:
            generation = score.get("generation") or {}
            case_metric_count = 0

            for metric in GENERATION_METRICS:
                item = generation.get(metric) or {}
                metric_status = item.get("status")
                value = as_float(item.get("score"))

                row[f"generation_{metric}"] = value
                row[f"generation_{metric}_status"] = metric_status

                if metric_status == "completed" and value is not None:
                    generation_values[metric].append(value)
                    case_metric_count += 1

                elif metric_status in ("failed", "error"):
                    generation_failed[metric] += 1

            if case_metric_count == len(GENERATION_METRICS):
                generation_fully_scored_cases += 1

        # Existing general ticket metrics.
        workflow = case.get("workflow_expected") or {}

        expected_ticket = workflow.get("ticket_expected")
        actual_ticket_count, actual_reasons = ticket_data(record)

        row["ticket_count_actual"] = actual_ticket_count
        row["ticket_reasons_actual"] = " | ".join(actual_reasons)

        if (
            isinstance(expected_ticket, bool)
            and actual_ticket_count is not None
            and completed
        ):
            actual_ticket = actual_ticket_count > 0

            if expected_ticket and actual_ticket:
                ticket_tp += 1
            elif not expected_ticket and actual_ticket:
                ticket_fp += 1
            elif expected_ticket and not actual_ticket:
                ticket_fn += 1
            else:
                ticket_tn += 1

        expected_count = workflow.get("ticket_count_expected")

        if (
            isinstance(expected_count, int)
            and not isinstance(expected_count, bool)
            and actual_ticket_count is not None
            and completed
        ):
            ticket_count_evaluated += 1
            ticket_count_correct += actual_ticket_count == expected_count
            row["ticket_count_expected"] = expected_count

        reason_assertion = workflow.get("ticket_reason_assertion")
        reason_exact = workflow.get("ticket_reason_exact")

        if (
            completed
            and actual_ticket_count is not None
            and actual_ticket_count > 0
        ):
            if isinstance(reason_exact, str):
                reason_evaluated += 1

                reason_correct += (
                    bool(actual_reasons)
                    and all(r == reason_exact for r in actual_reasons)
                )

            elif reason_assertion == "non_empty":
                reason_evaluated += 1

                reason_correct += (
                    bool(actual_reasons)
                    and all(bool(r.strip()) for r in actual_reasons)
                )

        # Failure handling: ALL 30 failure cases use the same contract.
        # PASS = exactly one ticket AND the expected ticket reason.
        # Timeout, missing ticket data, or incomplete execution = FAIL.
        failure_outcome = "not_applicable"
        failure_pass_value = None

        if scenario in FAILURE_SCENARIOS:
            bucket = failure_by_scenario[scenario]

            failure_eval += 1
            bucket["outcome_evaluated"] += 1

            if timed_out:
                bucket["timed_out"] += 1
                bucket["failed"] += 1
                failure_timeout += 1

                failure_outcome = "execution_timeout"
                failure_pass_value = False

            elif not completed or actual_ticket_count is None:
                bucket["failed"] += 1
                bucket["not_evaluated"] += 1
                failure_not_evaluated += 1

                failure_outcome = "incomplete_execution"
                failure_pass_value = False

            else:
                bucket["evaluated"] += 1

                passed = failure_reason_passes(
                    actual_ticket_count,
                    actual_reasons,
                    reason_exact,
                    reason_assertion,
                )

                if passed:
                    bucket["passed"] += 1
                    failure_pass += 1

                    failure_outcome = "passed"
                    failure_pass_value = True

                else:
                    bucket["failed"] += 1
                    failure_workflow_failed += 1

                    failure_outcome = "workflow_failure"
                    failure_pass_value = False

        row["ticket_expected"] = expected_ticket

        row["ticket_count_correct"] = (
            actual_ticket_count == expected_count
            if (
                isinstance(expected_count, int)
                and not isinstance(expected_count, bool)
                and actual_ticket_count is not None
                and completed
            )
            else None
        )

        row["ticket_reason_expected"] = (
            reason_exact or reason_assertion
        )

        row["failure_handling_outcome"] = failure_outcome
        row["failure_handling_pass"] = failure_pass_value

        case_rows.append(row)

    # Classification reports.
    class_reports = {
        field: classification_report(pairs)
        for field, pairs in classification_pairs.items()
    }

    field_macro = [
        report["macro_f1"]
        for report in class_reports.values()
        if report["macro_f1"] is not None
    ]

    overall_macro_f1 = (
        mean_of(field_macro)
        if len(field_macro) == len(CLASSIFICATION_FIELDS)
        else None
    )

    order_correct = sum(
        normalize_label(a) == normalize_label(b)
        for a, b in order_ref_pairs
    )

    order_report = {
        "evaluated_cases": len(order_ref_pairs),
        "correct_cases": order_correct,
        "exact_match_accuracy": (
            order_correct / len(order_ref_pairs)
            if order_ref_pairs
            else None
        ),
    }

    # Retrieval report.
    retrieval_report: dict[str, Any] = {
        "k": 3,
        "evaluated_cases": len(
            retrieval_global.get("recall_at_3", [])
        ),
        "metrics": {
            metric: mean_of(values)
            for metric, values in retrieval_global.items()
        },
        "by_complexity": {},
    }

    for complexity, metrics in retrieval_by_complexity.items():
        retrieval_report["by_complexity"][complexity] = {
            "evaluated_cases": len(
                metrics.get("recall_at_3", [])
            ),
            "metrics": {
                metric: mean_of(values)
                for metric, values in metrics.items()
            },
        }

    # Generation report.
    generation_report = {
        "expected_cases": generation_expected_cases,
        "fully_scored_cases": generation_fully_scored_cases,
        "coverage_rate": (
            generation_fully_scored_cases / generation_expected_cases
            if generation_expected_cases
            else None
        ),
        "metrics": {
            metric: {
                "mean_score": mean_of(generation_values.get(metric, [])),
                "evaluated_cases": len(
                    generation_values.get(metric, [])
                ),
                "failed_cases": generation_failed.get(metric, 0),
            }
            for metric in GENERATION_METRICS
        },
        "note": (
            "Generation scores are consumed from persisted offline "
            "judge results; this script never calls the judges."
        ),
    }

    # Ticket metrics.
    ticket_support = ticket_tp + ticket_fp + ticket_fn + ticket_tn

    ticket_precision = (
        ticket_tp / (ticket_tp + ticket_fp)
        if ticket_tp + ticket_fp
        else None
    )

    ticket_recall = (
        ticket_tp / (ticket_tp + ticket_fn)
        if ticket_tp + ticket_fn
        else None
    )

    ticket_f1 = (
        2 * ticket_precision * ticket_recall
        / (ticket_precision + ticket_recall)
        if (
            ticket_precision is not None
            and ticket_recall is not None
            and ticket_precision + ticket_recall
        )
        else None
    )

    ticket_accuracy = (
        (ticket_tp + ticket_tn) / ticket_support
        if ticket_support
        else None
    )

    # One failure-handling report across all failure scenarios.
    failure_eligible_cases = sum(
        failure_by_scenario[scenario]["eligible"]
        for scenario in FAILURE_SCENARIOS
    )

    failure_report = {
        "eligible_cases": failure_eligible_cases,
        "evaluated_cases": failure_eval,
        "passed_cases": failure_pass,
        "failed_cases": failure_eval - failure_pass,

        "workflow_assertion_evaluated_cases": (
            failure_eval - failure_timeout - failure_not_evaluated
        ),

        "workflow_assertion_failed_cases": failure_workflow_failed,
        "execution_timeout_cases": failure_timeout,
        "not_evaluated_cases": failure_not_evaluated,

        "success_rate": (
            failure_pass / failure_eligible_cases
            if failure_eligible_cases
            else None
        ),

        "by_scenario": {
            scenario: {
                **failure_by_scenario[scenario],
                "success_rate": (
                    failure_by_scenario[scenario]["passed"]
                    / failure_by_scenario[scenario]["eligible"]
                    if failure_by_scenario[scenario]["eligible"]
                    else None
                ),
            }
            for scenario in FAILURE_SCENARIOS
        },

        "definition": (
            "Failure-handling pass rate is calculated across all failure "
            "cases. A case passes only when exactly one ticket is created "
            "and its reason satisfies the dataset-defined exact or "
            "non-empty assertion. Incorrect ticket counts, incorrect "
            "reasons, execution timeouts, missing executions, and "
            "incomplete executions count as failures."
        ),
    }

    # Latency is measured only for successful completed executions.
    latency_report = {
        "evaluated_successful_executions": len(latencies),
        "mean_seconds": mean_of(latencies),
        "p50_seconds": percentile(latencies, 0.50),
        "p95_seconds": percentile(latencies, 0.95),
        "min_seconds": min(latencies) if latencies else None,
        "max_seconds": max(latencies) if latencies else None,
    }

    incomplete_ids = sorted(
        test_id
        for test_id in expected_ids & observed_ids
        if not has_valid_results(selected[test_id])
    )

    is_complete = not (
        missing_ids
        or incomplete_ids
        or input_errors
    )

    dataset_version = dataset.get("dataset_version")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),

        "dataset": {
            "name": dataset.get("dataset_name"),
            "version": dataset_version,
            "sha256": dataset_hash,
            "expected_cases": len(expected_ids),
        },

        "benchmark_integrity": {
            "observed_unique_cases": len(
                observed_ids & expected_ids
            ),
            "is_complete": is_complete,
            "missing_case_ids": missing_ids,
            "incomplete_case_ids": incomplete_ids,
            "selection_rule": SELECTION_RULE,
            "unexpected_case_ids": extra_ids,
            "duplicate_attempts_by_case": {},
            "case_file_count": len({
                r.get("_source_file")
                for r in selected.values()
            }),
            "input_errors": input_errors,
            "run_metadata": metadata,
        },

        "classification": {
            "fields": class_reports,
            "overall_macro_f1": {
                "score": overall_macro_f1,
                "aggregation": (
                    "unweighted mean of language, intent, queue "
                    "and sentiment field-level Macro-F1"
                ),
                "evaluated_fields": len(field_macro),
            },
            "order_reference": order_report,
        },

        "retrieval": retrieval_report,
        "generation": generation_report,

        "ticket_creation": {
            "evaluated_cases": ticket_support,
            "tp": ticket_tp,
            "fp": ticket_fp,
            "fn": ticket_fn,
            "tn": ticket_tn,
            "precision": ticket_precision,
            "recall": ticket_recall,
            "f1": ticket_f1,
            "accuracy": ticket_accuracy,
            "count_accuracy": (
                ticket_count_correct / ticket_count_evaluated
                if ticket_count_evaluated
                else None
            ),
            "count_evaluated_cases": ticket_count_evaluated,
            "reason_accuracy": (
                reason_correct / reason_evaluated
                if reason_evaluated
                else None
            ),
            "reason_evaluated_cases": reason_evaluated,
        },

        "failure_handling": failure_report,

        "operations": {
            "execution_status_counts": dict(execution_status_counts),
            "latency": latency_report,
        },

        "case_status": {
            "selected_cases": len(selected),
            "missing_cases": len(missing_ids),
            "unexpected_cases": len(extra_ids),
        },

        "resume_metrics_note": (
            "Do not publish a metric as covering all 60 cases unless "
            "its evaluated-case count and coverage support that claim. "
            "This dataset is manually curated and is not statistically "
            "representative of production traffic."
        ),
    }

    return report, case_rows


def write_markdown(
    report: dict[str, Any],
    path: Path,
) -> None:

    cls = report["classification"]
    ret = report["retrieval"]
    gen = report["generation"]
    ticket = report["ticket_creation"]
    failure = report["failure_handling"]
    latency = report["operations"]["latency"]

    def fmt(value: Any) -> str:
        if value is None:
            return "—"

        if isinstance(value, float):
            return f"{value:.4f}"

        return str(value)

    integrity = report["benchmark_integrity"]

    title = "# Customer Support AI — Final Benchmark"
    warning: list[str] = []

    if not integrity["is_complete"]:
        title = "# Customer Support AI — INCOMPLETE Benchmark"

        warning = [
            f"> **Do not report these results as a complete "
            f"{report['dataset']['expected_cases']}-case benchmark.** "
            f"Missing cases: {len(integrity['missing_case_ids'])}; "
            f"incomplete cases: {len(integrity['incomplete_case_ids'])}; "
            f"input errors: {len(integrity['input_errors'])}.",
            "",
        ]

    lines = [
        title,
        "",
        *warning,

        f"- Generated: {report['generated_at']}",
        f"- Dataset version: {report['dataset']['version']}",
        f"- Dataset SHA-256: `{report['dataset']['sha256']}`",
        f"- Expected cases: {report['dataset']['expected_cases']}",

        "",
        "## Executive metrics",
        "",
        "| Metric | Result | Evaluated cases |",
        "|---|---:|---:|",

        f"| Overall classification Macro-F1 | "
        f"{fmt(cls['overall_macro_f1']['score'])} | "
        f"see field breakdown |",

        f"| Retrieval Recall@3 | "
        f"{fmt(ret['metrics'].get('recall_at_3'))} | "
        f"{ret['evaluated_cases']} |",

        f"| Faithfulness | "
        f"{fmt(gen['metrics']['faithfulness']['mean_score'])} | "
        f"{gen['metrics']['faithfulness']['evaluated_cases']} |",

        f"| Answer correctness | "
        f"{fmt(gen['metrics']['answer_correctness']['mean_score'])} | "
        f"{gen['metrics']['answer_correctness']['evaluated_cases']} |",

        f"| Answer completeness | "
        f"{fmt(gen['metrics']['answer_completeness']['mean_score'])} | "
        f"{gen['metrics']['answer_completeness']['evaluated_cases']} |",

        f"| Failure-handling pass rate | "
        f"{fmt(failure['success_rate'])} | "
        f"{failure['passed_cases']}/{failure['eligible_cases']} |",

        f"| P50 latency (seconds) | "
        f"{fmt(latency['p50_seconds'])} | "
        f"{latency['evaluated_successful_executions']} |",

        f"| P95 latency (seconds) | "
        f"{fmt(latency['p95_seconds'])} | "
        f"{latency['evaluated_successful_executions']} |",

        "",
        "## Classification",
        "",
        "| Field | Accuracy | Macro-F1 | Evaluated |",
        "|---|---:|---:|---:|",
    ]

    for field, values in cls["fields"].items():
        lines.append(
            f"| {field} | {fmt(values['accuracy'])} | "
            f"{fmt(values['macro_f1'])} | {values['count']} |"
        )

    lines += [
        "",
        "## Retrieval by complexity",
        "",
        "| Complexity | Cases | Precision@3 | Recall@3 | "
        "Hit@3 | MRR@3 | NDCG@3 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for complexity, values in ret["by_complexity"].items():
        metrics = values["metrics"]

        lines.append(
            f"| {complexity} | {values['evaluated_cases']} | "
            f"{fmt(metrics.get('precision_at_3'))} | "
            f"{fmt(metrics.get('recall_at_3'))} | "
            f"{fmt(metrics.get('hit_at_3'))} | "
            f"{fmt(metrics.get('mrr_at_3'))} | "
            f"{fmt(metrics.get('ndcg_at_3'))} |"
        )

    lines += [
        "",
        "## Generation evaluation",
        "",
        "| Metric | Mean score | Evaluated | Failed |",
        "|---|---:|---:|---:|",
    ]

    for metric, values in gen["metrics"].items():
        lines.append(
            f"| {metric} | {fmt(values['mean_score'])} | "
            f"{values['evaluated_cases']} | {values['failed_cases']} |"
        )

    lines += [
        "",
        "## Ticket creation and failure handling",
        "",

        f"- Ticket precision / recall / F1: "
        f"{fmt(ticket['precision'])} / "
        f"{fmt(ticket['recall'])} / "
        f"{fmt(ticket['f1'])}",

        f"- Ticket-count accuracy: "
        f"{fmt(ticket['count_accuracy'])} "
        f"({ticket['count_evaluated_cases']} cases)",

        f"- Ticket-reason accuracy: "
        f"{fmt(ticket['reason_accuracy'])} "
        f"({ticket['reason_evaluated_cases']} cases)",

        f"- Failure-handling pass rate: "
        f"{fmt(failure['success_rate'])} "
        f"({failure['passed_cases']}/{failure['eligible_cases']})",

        f"- Total failure cases: {failure['eligible_cases']}",
        f"- Passed cases: {failure['passed_cases']}",
        f"- Failed cases: {failure['failed_cases']}",
        f"- Execution timeouts: {failure['execution_timeout_cases']}",
        f"- Other incomplete or missing executions: "
        f"{failure['not_evaluated_cases']}",

        "",
        "Every failure case is evaluated using the same ticket contract: "
        "exactly one ticket with the expected ticket reason. Timeouts "
        "and incomplete executions count as failures.",

        "",
        "## Coverage",
        "",

        f"- Generation fully scored: "
        f"{gen['fully_scored_cases']}/{gen['expected_cases']}",
    ]

    for name, counts in failure["by_scenario"].items():
        lines.append(
            f"- {name}: {counts['passed']}/{counts['eligible']} passed; "
            f"{counts['failed']} failed; "
            f"{counts['timed_out']} timeouts"
        )

    lines += [
        "",
        "## Benchmark integrity",
        "",

        f"- Complete: {'yes' if integrity['is_complete'] else 'no'}",

        f"- Missing case IDs: "
        f"{', '.join(integrity['missing_case_ids']) or 'none'}",

        f"- Incomplete case IDs: "
        f"{', '.join(integrity['incomplete_case_ids']) or 'none'}",

        *[
            f"- Input error: {error}"
            for error in integrity["input_errors"]
        ],

        f"- Retry selection: {integrity['selection_rule']}",
        f"- Missing cases: {report['case_status']['missing_cases']}",
        f"- Unexpected cases: {report['case_status']['unexpected_cases']}",
        f"- Selected cases: {report['case_status']['selected_cases']}",

        "",
        "## Execution status counts",
        "",
    ]

    for status, count in sorted(
        report["operations"]["execution_status_counts"].items()
    ):
        lines.append(f"- {status}: {count}")

    lines += [
        "",
        "## Interpretation notes",
        "",
        report["resume_metrics_note"],
        "",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate all customer-support benchmark case results."
        )
    )

    parser.add_argument(
        "--dataset",
        default="datasets/customer_support_eval_dataset_v2.json",
    )

    parser.add_argument(
        "--reports-dir",
        default="reports",
    )

    parser.add_argument(
        "--output-dir",
        default="reports/final",
    )

    parser.add_argument(
        "--allow-dataset-mismatch",
        action="store_true",
        help=(
            "Allow run metadata with a different dataset hash/version; "
            "use only for investigation."
        ),
    )

    args = parser.parse_args()

    dataset_path = Path(args.dataset).resolve()
    reports_dir = Path(args.reports_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not dataset_path.exists():
        print(
            f"ERROR: dataset not found: {dataset_path}",
            file=sys.stderr,
        )
        return 2

    if not reports_dir.exists():
        print(
            f"ERROR: reports directory not found: {reports_dir}",
            file=sys.stderr,
        )
        return 2

    try:
        dataset = read_json(dataset_path)
        dataset_hash = sha256_file(dataset_path)

        metadata = load_run_metadata(reports_dir, output_dir)

        mismatches = []

        for item in metadata:
            run_hash = item.get("dataset_sha256")
            run_version = item.get("dataset_version")

            if run_hash and run_hash != dataset_hash:
                mismatches.append(
                    f"{item['run_id']}: run hash {run_hash} "
                    f"!= current dataset hash {dataset_hash}"
                )

            if (
                run_version
                and str(run_version) != str(dataset.get("dataset_version"))
            ):
                mismatches.append(
                    f"{item['run_id']}: run version {run_version} "
                    f"!= dataset version {dataset.get('dataset_version')}"
                )

        if mismatches and not args.allow_dataset_mismatch:
            print(
                "ERROR: dataset/run metadata mismatch. "
                "No metrics were generated.",
                file=sys.stderr,
            )

            for item in mismatches:
                print(f"  - {item}", file=sys.stderr)

            print(
                "Use the exact dataset version used for the runs, "
                "or pass --allow-dataset-mismatch for diagnostic-only aggregation.",
                file=sys.stderr,
            )

            return 3

        case_files = discover_case_files(reports_dir, output_dir)

        if not case_files:
            print(
                f"ERROR: no *_case_results.jsonl files found under "
                f"{reports_dir}",
                file=sys.stderr,
            )
            return 2

        records, input_errors = load_records(case_files)

        selected, duplicate_counts = select_latest_records(records)

        report, case_rows = aggregate(
            dataset,
            selected,
            dataset_hash,
            metadata,
            input_errors,
        )

        report["benchmark_integrity"][
            "duplicate_attempts_by_case"
        ] = duplicate_counts

        if mismatches:
            report["benchmark_integrity"][
                "dataset_mismatch_warnings"
            ] = mismatches

            report["benchmark_integrity"]["diagnostic_only"] = True

        output_dir.mkdir(parents=True, exist_ok=True)

        json_path = output_dir / "final_benchmark.json"
        csv_path = output_dir / "final_case_results.csv"
        md_path = output_dir / "final_benchmark_report.md"

        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        fieldnames = sorted({
            key
            for row in case_rows
            for key in row
        })

        with csv_path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()
            writer.writerows(case_rows)

        write_markdown(report, md_path)

        print("Benchmark aggregation completed.")

        integrity = report["benchmark_integrity"]

        if not integrity["is_complete"]:
            print(
                "WARNING: benchmark is INCOMPLETE; "
                "see the integrity section of the report."
            )

        for error in input_errors:
            print(f"Input error: {error}", file=sys.stderr)

        failure = report["failure_handling"]

        print(
            f"Cases found: "
            f"{integrity['observed_unique_cases']}/"
            f"{report['dataset']['expected_cases']}"
        )

        print(
            f"Missing cases: "
            f"{report['case_status']['missing_cases']}"
        )

        print(
            f"Duplicate attempts: "
            f"{len(duplicate_counts)} test IDs with retries"
        )

        print(
            f"Overall Macro-F1: "
            f"{report['classification']['overall_macro_f1']['score']}"
        )

        print(
            f"Recall@3: "
            f"{report['retrieval']['metrics'].get('recall_at_3')}"
        )

        print(
            f"Faithfulness: "
            f"{report['generation']['metrics']['faithfulness']['mean_score']}"
        )

        print(
            f"Failure handling: "
            f"{failure['passed_cases']}/{failure['eligible_cases']} "
            f"= {failure['success_rate']}"
        )

        print(
            f"  Total failure cases: {failure['eligible_cases']}"
        )

        print(
            f"  Completed ticket assertions: "
            f"{failure['workflow_assertion_evaluated_cases']}"
        )

        print(
            f"  Ticket assertion failures: "
            f"{failure['workflow_assertion_failed_cases']}"
        )

        print(
            f"  Timeouts counted as failures: "
            f"{failure['execution_timeout_cases']}"
        )

        print(
            f"  Other incomplete or missing cases counted as failures: "
            f"{failure['not_evaluated_cases']}"
        )

        print(
            f"Outputs:\n  {json_path}\n  {csv_path}\n  {md_path}"
        )

        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
