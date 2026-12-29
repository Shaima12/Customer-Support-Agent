from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .collector import collect_case_results
from .dataset import load_dataset
from .observability import LangfuseReporter
from .scoring import score_case, aggregate_report
from .supabase_rest import SupabaseRest

CLASSIFICATION_FIELDS = ("language", "intent", "queue", "sentiment")
VALID_BENCHMARK_ORDER_NUMBER = "ZEN-10001"

# These scenarios require a generated AI response before the case is ready.
SCENARIOS_WITH_AI_REPLY = {
    "normal_answerable"}

CHECKPOINT_SCHEMA_VERSION = 1


class LiveRunConfigurationError(RuntimeError):
    pass


class AmbiguousExecutionError(RuntimeError):
    """Raised when an existing test message cannot be safely identified."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y"}


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise LiveRunConfigurationError(
            f"Missing required environment variable: {name}"
        )
    return value


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:1000]


def _dataset_sha256(
    dataset_path: str | Path,
    dataset: dict[str, Any] | None = None,
) -> str:
    """Hash the exact dataset file; fall back to canonical JSON for test doubles.

    Live runs always have a real dataset file and therefore hash its exact bytes.
    Unit tests may monkeypatch load_dataset and supply a non-existent placeholder
    path; canonical serialization keeps those tests deterministic without
    weakening the live-run reproducibility check.
    """
    path = Path(dataset_path)
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        if dataset is None:
            raise
        payload = json.dumps(
            dataset, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    """Write a file atomically so an interrupted write preserves the prior file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    content = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    _atomic_write_text(path, content)


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "".join(
        json.dumps(row, ensure_ascii=False, default=str) + "\n"
        for row in rows
    )
    _atomic_write_text(path, content)


def check_live_config() -> dict[str, str]:
    if os.getenv("EVAL_ENVIRONMENT", "").lower() != "staging":
        raise LiveRunConfigurationError(
            "Live runs are blocked unless EVAL_ENVIRONMENT=staging."
        )

    if not _env_bool("EVAL_ALLOW_LIVE", False):
        raise LiveRunConfigurationError(
            "Set EVAL_ALLOW_LIVE=true only after verifying the target project."
        )

    return {
        "supabase_url": _required_env("SUPABASE_URL"),
        "service_role_key": _required_env("SUPABASE_SERVICE_ROLE_KEY"),
        "customer_id": _required_env("EVAL_CUSTOMER_ID"),
        "channel": _required_env("EVAL_CHANNEL"),
    }


def preflight(
    db: SupabaseRest,
    dataset: dict[str, Any],
    customer_id: str | None = None,
) -> dict[str, Any]:
    if customer_id:
        customers = db.select(
            "customers",
            {"id": f"eq.{customer_id}"},
            columns="id",
            limit=1,
        )
        if not customers:
            raise LiveRunConfigurationError(
                "EVAL_CUSTOMER_ID does not exist in the configured project."
            )

    snapshot = dataset["knowledge_base_snapshot"]["chunks"]
    ids = [c["chunk_id"] for c in snapshot]

    all_chunk_rows = db.select(
        "faq_chunks",
        columns="id",
        limit=1000,
    )
    live_corpus_ids = {
        row["id"] for row in all_chunk_rows if row.get("id")
    }
    snapshot_ids = set(ids)

    if live_corpus_ids != snapshot_ids:
        added = sorted(live_corpus_ids - snapshot_ids)
        missing_from_live = sorted(snapshot_ids - live_corpus_ids)
        raise LiveRunConfigurationError(
            "FAQ corpus differs from the benchmark snapshot. "
            f"New chunk IDs={added[:20]}; "
            f"missing chunk IDs={missing_from_live[:20]}. "
            "Re-review and version the golden dataset before running."
        )

    current_rows = db.select(
        "faq_chunks",
        {"id": "in.(" + ",".join(ids) + ")"},
        columns="id,article_id,chunk_reference,chunk_index,content",
    )
    current = {x["id"]: x for x in current_rows}

    missing = sorted(set(ids) - set(current))
    mismatches = []

    for snap in snapshot:
        row = current.get(snap["chunk_id"])
        if row:
            db_hash = hashlib.sha256(
                (row.get("content") or "").encode("utf-8")
            ).hexdigest()
            changed = (
                row.get("article_id") != snap["article_id"]
                or row.get("chunk_reference") != snap["chunk_reference"]
                or db_hash != snap.get("content_sha256")
            )
            if changed:
                mismatches.append({
                    "chunk_id": snap["chunk_id"],
                    "snapshot_reference": snap["chunk_reference"],
                    "database_reference": row.get("chunk_reference"),
                    "content_hash_matches": (
                        db_hash == snap.get("content_sha256")
                    ),
                })

    if missing or mismatches:
        raise LiveRunConfigurationError(
            f"Knowledge-base snapshot mismatch. "
            f"Missing IDs={missing}; mismatches={mismatches}"
        )

    # Guard the benchmark's message-level order-reference design: the LLM must
    # actually receive ZEN-10001 in each non-order-failure customer message.
    reference_mismatches = []
    for case in dataset["cases"]:
        expected_ref = case.get("classification_expected", {}).get("order_reference")
        message = case.get("message", "")
        if case.get("scenario") == "order_not_found":
            if expected_ref is not None and str(expected_ref) not in message:
                reference_mismatches.append(case.get("test_id"))
        else:
            if expected_ref != VALID_BENCHMARK_ORDER_NUMBER or VALID_BENCHMARK_ORDER_NUMBER not in message:
                reference_mismatches.append(case.get("test_id"))
    if reference_mismatches:
        raise LiveRunConfigurationError(
            "Dataset order-reference messages/labels are inconsistent for cases: "
            f"{reference_mismatches}. Non-order-failure messages must contain "
            f"{VALID_BENCHMARK_ORDER_NUMBER}; order-not-found fake references must appear in their messages."
        )

    # Verify the one real order shared by all non-order-failure test cases.
    # It must exist exactly once and belong to the configured evaluation customer.
    valid_order_rows = db.select(
        "orders",
        {"order_number": f"eq.{VALID_BENCHMARK_ORDER_NUMBER}"},
        columns="id,customer_id,order_number",
        limit=2,
    )
    if len(valid_order_rows) != 1:
        raise LiveRunConfigurationError(
            f"Expected exactly one benchmark order {VALID_BENCHMARK_ORDER_NUMBER}, "
            f"found {len(valid_order_rows)}. Verify the staging orders fixture."
        )
    valid_order = valid_order_rows[0]
    if customer_id and valid_order.get("customer_id") != customer_id:
        raise LiveRunConfigurationError(
            f"Benchmark order {VALID_BENCHMARK_ORDER_NUMBER} does not belong to "
            "EVAL_CUSTOMER_ID. Verify the customer/order fixture before running."
        )

    # The five fake references used by F26-F30 must not exist anywhere in orders.
    order_refs = dataset["test_setup"]["order_numbers_to_preflight"]
    existing_orders = []
    for ref in order_refs:
        rows = db.select(
            "orders",
            {"order_number": f"eq.{ref}"},
            columns="id,customer_id,order_number",
            limit=2,
        )
        if rows:
            existing_orders.extend(rows)

    if existing_orders:
        raise LiveRunConfigurationError(
            "Some fake order references already exist in orders. "
            "Change test references before running: "
            + json.dumps(existing_orders, ensure_ascii=False)
        )

    return {
        "synthetic_customer_verified": bool(customer_id),
        "chunk_snapshot_verified": True,
        "chunk_count_verified": len(current_rows),
        "faq_corpus_exact_match": True,
        "fake_order_references_absent": True,
        "fake_order_reference_count": len(order_refs),
        "benchmark_order_verified": True,
        "benchmark_order_number": VALID_BENCHMARK_ORDER_NUMBER,
        "benchmark_order_customer_match": True,
    }


def _is_ready(case: dict[str, Any], collected: dict[str, Any]) -> bool:
    """Check that the outputs required by this test case are persisted."""
    cls = collected.get("classification_actual", {})
    if not all(cls.get(key) not in (None, "") for key in CLASSIFICATION_FIELDS):
        return False

    scenario = case["scenario"]
    if (
        scenario in SCENARIOS_WITH_AI_REPLY
        and not collected.get("ai_response")
    ):
        return False

    workflow_expected = case.get("workflow_expected", {})
    expected_ticket = workflow_expected.get("ticket_expected")
    expected_count = workflow_expected.get("ticket_count_expected")
    tickets = collected.get("tickets") or []

    # Use the dataset's explicit expectations, not a partial scenario list.
    required_ticket_count = 0
    if isinstance(expected_count, int) and expected_count > 0:
        required_ticket_count = expected_count
    elif expected_ticket is True:
        required_ticket_count = 1

    if len(tickets) < required_ticket_count:
        return False

    # If a reason is expected, wait for the persisted ticket reason field.
    if case.get("reason") and required_ticket_count:
        if not any(ticket.get("reason") not in (None, "") for ticket in tickets):
            return False

    # Verify the extracted reference for order-not-found cases.
    if scenario == "order_not_found":
        expected_ref = (
            case.get("classification_expected", {}).get("order_reference")
        )
        actual_ref = cls.get("order_reference")
        if expected_ref is None:
            if actual_ref not in (None, ""):
                return False
        elif str(actual_ref) != str(expected_ref):
            return False

    return True


def _poll_case(
    db: SupabaseRest,
    case: dict[str, Any],
    conversation_id: str,
    message_id: str,
    timeout_seconds: int,
    poll_seconds: float,
    settle_seconds: float,
) -> tuple[dict[str, Any], bool, str | None]:
    """Poll an already-submitted message; never submit it again here."""
    deadline = time.monotonic() + timeout_seconds
    collected: dict[str, Any] = {}
    last_error: str | None = None
    settle_performed = False

    while time.monotonic() < deadline:
        try:
            collected = collect_case_results(db, conversation_id, message_id)
            last_error = None

            if _is_ready(case, collected):
                if not settle_performed:
                    settle_performed = True
                    remaining = max(0.0, deadline - time.monotonic())
                    wait_for = min(max(0.0, settle_seconds), remaining)
                    if wait_for:
                        time.sleep(wait_for)
                    # Re-read after settling so late ticket writes/duplicates
                    # are visible in the final collected snapshot.
                    collected = collect_case_results(
                        db, conversation_id, message_id
                    )
                    if _is_ready(case, collected):
                        return collected, True, None
                    continue

                return collected, True, None

        except Exception as exc:
            last_error = f"collection failed: {_describe(exc)}"

        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(max(0.05, poll_seconds), remaining))

    return collected, False, last_error


def _find_existing_message(
    db: SupabaseRest,
    external_message_id: str,
    expected_content: str,
) -> dict[str, Any] | None:
    """Find an existing message by its stable evaluation id.

    A failed lookup is deliberately allowed to raise: we must not create a
    second message when we cannot establish whether the first one exists.
    """
    rows = db.select(
        "messages",
        {"external_message_id": f"eq.{external_message_id}"},
        columns="id,conversation_id,external_message_id,sender_type,content",
        limit=2,
    )

    if len(rows) > 1:
        raise AmbiguousExecutionError(
            f"Multiple messages exist for external_message_id={external_message_id}. "
            "Refusing to submit another customer message."
        )

    if not rows:
        return None

    existing = rows[0]
    if not existing.get("id") or not existing.get("conversation_id"):
        raise AmbiguousExecutionError(
            f"Existing message for {external_message_id} is missing its IDs."
        )
    if existing.get("sender_type") != "customer":
        raise AmbiguousExecutionError(
            f"Existing message for {external_message_id} is not a customer message."
        )
    if existing.get("content") != expected_content:
        raise AmbiguousExecutionError(
            f"Existing message content differs for {external_message_id}. "
            "Refusing to reuse or duplicate it."
        )

    return existing


def _run_single_case(
    db: SupabaseRest,
    case: dict[str, Any],
    customer_id: str,
    channel: str,
    run_id: str,
    timeout_seconds: int,
    poll_seconds: float,
    settle_seconds: float,
) -> dict[str, Any]:
    """Execute or reconcile one case using a stable external message ID."""
    started = time.perf_counter()
    started_at = _utc_now()
    external_message_id = f"eval:{run_id}:{case['test_id']}"

    conversation_id: str | None = None
    message_id: str | None = None
    collected: dict[str, Any] = {}
    error: str | None = None
    completed = False
    reused_existing_message = False

    try:
        # First reconcile an earlier submission. This is essential after a
        # process interruption or an ambiguous network response from Supabase.
        existing = _find_existing_message(
            db,
            external_message_id,
            case["message"],
        )

        if existing:
            reused_existing_message = True
            conversation_id = existing["conversation_id"]
            message_id = existing["id"]
        else:
            conversation = db.insert(
                "conversations",
                {
                    "customer_id": customer_id,
                    "channel": channel,
                },
            )
            conversation_id = conversation.get("id")
            if not conversation_id:
                raise RuntimeError(
                    f"Could not obtain conversation id for {case['test_id']}."
                )

            try:
                message = db.insert(
                    "messages",
                    {
                        "conversation_id": conversation_id,
                        "sender_type": "customer",
                        "content": case["message"],
                        "external_message_id": external_message_id,
                    },
                )
                message_id = message.get("id")
                if not message_id:
                    raise RuntimeError(
                        f"Could not obtain message id for {case['test_id']}."
                    )
            except Exception:
                # The insert may have committed even if the client did not
                # receive its response. Reconcile before considering a retry.
                existing_after_error = _find_existing_message(
                    db,
                    external_message_id,
                    case["message"],
                )
                if existing_after_error is None:
                    raise
                reused_existing_message = True
                conversation_id = existing_after_error["conversation_id"]
                message_id = existing_after_error["id"]

        collected, completed, error = _poll_case(
            db,
            case,
            conversation_id,
            message_id,
            timeout_seconds,
            poll_seconds,
            settle_seconds,
        )

    except AmbiguousExecutionError as exc:
        error = _describe(exc)
    except Exception as exc:
        error = f"submission/reconciliation failed: {_describe(exc)}"

    latency = time.perf_counter() - started
    status = "completed" if completed else ("error" if error else "timeout")

    return {
        "run_id": run_id,
        "test_id": case["test_id"],
        "external_message_id": external_message_id,
        "conversation_id": conversation_id,
        "message_id": message_id,
        "reused_existing_message": reused_existing_message,
        "status": status,
        "error": error,
        "completed": completed,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "latency_seconds": round(latency, 4),
        "raw": collected,
    }


def _error_score(case: dict[str, Any], error: str) -> dict[str, Any]:
    """Represent a scoring result separately from the execution status."""
    return {
        "test_id": case["test_id"],
        "scenario": case["scenario"],
        "rag_complexity": case.get("rag_complexity"),
        "score_status": "not_evaluated",
        "score_error": error,
        "ticket_exists": None,
        "classification": {},
        "retrieval": None,
        "workflow": {},
        "generation": None,
        "generation_status": (
            "pending_offline"
            if case["scenario"] == "normal_answerable"
            else "not_applicable"
        ),
        "actual": None,
    }


def _discard_unverified_passes(
    scored: dict[str, Any],
    collected: dict[str, Any],
) -> None:
    """Do not treat incomplete ticket observations as definitive outcomes."""
    workflow = scored.get("workflow", {})
    # A timed-out workflow gives no final evidence about tickets, however many
    # were observed: more could still arrive or a reason could still be written.
    creation_check = workflow.get("ticket_expected")
    if creation_check:
        creation_check.update({
            "expected_unverified": creation_check.get("expected"),
            "actual_unverified": creation_check.get("actual"),
            "expected": None,
            "actual": None,
            "pass": None,
        })

    count_check = workflow.get("ticket_count")
    if count_check:
        count_check.update({
            "expected_unverified": count_check.get("expected"),
            "actual_unverified": count_check.get("actual"),
            "expected": None,
            "actual": None,
            "pass": None,
        })

    reason_check = workflow.get("ticket_reason")
    if reason_check:
        reason_check.update({
            "expected_unverified": reason_check.get("expected"),
            "actual_unverified": reason_check.get("actual"),
            "expected": None,
            "actual": None,
            "pass": None,
        })


def _evaluate_case(case: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Run deterministic scoring only; generation judging runs offline later."""
    if raw["status"] == "error":
        return _error_score(case, raw.get("error") or "Execution failed.")

    collected = raw.get("raw") or {}
    scored = score_case(case, collected)
    scored["rag_complexity"] = case.get("rag_complexity")
    scored["execution_status"] = raw["status"]
    scored["score_status"] = "completed"
    scored["score_error"] = None
    scored["ticket_exists"] = bool(collected.get("tickets"))

    # Remove obsolete audit-related output fields if present.
    actual = scored.get("actual") or {}
    for key in (
        "audit_workflows",
        "audit_event_count",
        "workflow_durations_seconds",
    ):
        actual.pop(key, None)

    if raw["status"] == "timeout":
        _discard_unverified_passes(scored, collected)

    # Live agent execution and LLM judging are deliberately separate. This
    # preserves successful workflow results when the judge API is rate-limited.
    scored["generation"] = None
    scored["generation_status"] = (
        "pending_offline"
        if (
            case["scenario"] == "normal_answerable"
            and collected.get("ai_response")
        )
        else "not_applicable"
    )
    return scored


def _build_summary(
    scores: list[dict[str, Any]],
    raw_results: list[dict[str, Any]],
    run_meta: dict[str, Any],
    selected_case_count: int | None = None,
    execution_attempts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate quality metrics only over completed, deterministically scored cases."""
    eligible = [
        (score, raw)
        for score, raw in zip(scores, raw_results)
        if raw.get("status") == "completed"
        and score.get("score_status") == "completed"
    ]

    if eligible:
        summary = aggregate_report(
            [score for score, _ in eligible],
            [raw for _, raw in eligible],
            run_meta,
        )
        summary.pop("workflow_durations", None)
    else:
        failure_scenarios = {
            "angry_customer_escalation",
            "out_of_scope_low_rag_confidence",
            "order_not_found",
        }

        selected_failure_cases = sum(
            int(count)
            for scenario, count in run_meta.get(
                "selected_scenario_counts", {}
            ).items()
            if scenario in failure_scenarios
        )

        summary = {
            "run": run_meta,
            "completed_cases": 0,
            "timed_out_cases": 0,
            "classification": {},
            "retrieval": {"evaluated_cases": 0},
            "generation": {},
            "ticket_metrics": {},
            "failure_handling": {
                "selected_failure_cases": selected_failure_cases,
                "evaluated_cases": 0,
                "passed_cases": 0,
                "failed_cases": 0,
                "success_rate": None,
                "coverage_rate": 0.0 if selected_failure_cases else None,
                "complete_coverage": selected_failure_cases == 0,
                "pass_definition": (
                    "ticket created AND exactly one ticket AND canonical reason matches"
                ),
            },
            "latency": {
                "count": 0,
                "mean_seconds": None,
                "p50_seconds": None,
                "p95_seconds": None,
                "min_seconds": None,
                "max_seconds": None,
            },
        }

    # Counts must describe the whole selected run, not just eligible quality
    # observations passed to aggregate_report().
    statuses = [raw.get("status", "unknown") for raw in raw_results]
    status_counts: dict[str, int] = {}
    for status in statuses:
        status_counts[status] = status_counts.get(status, 0) + 1

    total_selected = (
        selected_case_count if selected_case_count is not None else len(raw_results)
    )
    completed_count = status_counts.get("completed", 0)
    timeout_count = status_counts.get("timeout", 0)
    error_count = status_counts.get("error", 0)

    summary["cases_selected"] = total_selected
    summary["cases_executed"] = len(raw_results)
    summary["completed_cases"] = completed_count
    summary["timed_out_cases"] = timeout_count
    summary["errored_cases"] = error_count
    summary["pending_cases"] = max(0, total_selected - len(raw_results))
    summary["case_status_counts"] = status_counts
    summary["execution_attempt_count"] = len(execution_attempts or [])
    summary["quality_evaluated_cases"] = len(eligible)
    summary["errored_test_ids"] = [
        raw["test_id"] for raw in raw_results
        if raw.get("status") == "error"
    ]
    summary["timed_out_test_ids"] = [
        raw["test_id"] for raw in raw_results
        if raw.get("status") == "timeout"
    ]
    normal_case_ids = {
        score.get("test_id")
        for score in scores
        if score.get("scenario") == "normal_answerable"
    }
    raw_by_test_id = {raw.get("test_id"): raw for raw in raw_results}
    eligible_normal_cases = sum(
        1
        for test_id in normal_case_ids
        if (raw_by_test_id.get(test_id) or {}).get("status") == "completed"
        and (raw_by_test_id.get(test_id) or {}).get("raw", {}).get("ai_response")
    )
    selected_scenario_counts = run_meta.get("selected_scenario_counts", {})
    summary["generation_evaluation"] = {
        "status": "not_run_during_live_execution",
        "reason": "Generation judging is a separate offline stage.",
        "expected_normal_cases": int(selected_scenario_counts.get("normal_answerable", len(normal_case_ids))),
        "eligible_normal_cases_with_response": eligible_normal_cases,
        "scored_normal_cases": sum(
            1 for score in scores
            if score.get("scenario") == "normal_answerable"
            and score.get("generation_status") == "completed"
        ),
    }

    # Preserve the prior top-level field for compatibility with existing reports.
    reason_checks = [
        score.get("workflow", {}).get("ticket_reason")
        for score, _ in eligible
        if score.get("workflow", {}).get("ticket_reason")
    ]
    reason_evaluated = [
        check for check in reason_checks if check.get("pass") is not None
    ]
    reason_correct = sum(check.get("pass") is True for check in reason_evaluated)
    summary["ticket_reason_metrics"] = {
        "evaluated": len(reason_evaluated),
        "correct": reason_correct,
        "accuracy": (
            reason_correct / len(reason_evaluated)
            if reason_evaluated else None
        ),
    }

    return summary


def _ordered_values(
    selected_test_ids: list[str],
    records: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [records[test_id] for test_id in selected_test_ids if test_id in records]


def _persist_run_state(
    output_dir: Path,
    run_id: str,
    run_meta: dict[str, Any],
    dataset_hash: str,
    selected_test_ids: list[str],
    raw_results_by_id: dict[str, dict[str, Any]],
    case_scores_by_id: dict[str, dict[str, Any]],
    execution_attempts: list[dict[str, Any]],
    state: str = "running",
) -> None:
    """Persist authoritative checkpoint and readable JSONL exports atomically."""
    checkpoint = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "state": state,
        "run_id": run_id,
        "dataset_sha256": dataset_hash,
        "selected_test_ids": selected_test_ids,
        "run": run_meta,
        "raw_results_by_id": raw_results_by_id,
        "case_scores_by_id": case_scores_by_id,
        "execution_attempts": execution_attempts,
        "updated_at": _utc_now(),
    }

    checkpoint_path = output_dir / f"run_{run_id}_checkpoint.json"
    _atomic_write_json(checkpoint_path, checkpoint)

    case_rows = []
    for test_id in selected_test_ids:
        if test_id in raw_results_by_id:
            case_rows.append({
                "run_id": run_id,
                "test_id": test_id,
                "raw_result": raw_results_by_id[test_id],
                "case_score": case_scores_by_id.get(test_id),
            })

    _atomic_write_jsonl(
        output_dir / f"run_{run_id}_case_results.jsonl",
        case_rows,
    )
    _atomic_write_jsonl(
        output_dir / f"run_{run_id}_execution_attempts.jsonl",
        execution_attempts,
    )

    manifest = {
        "run_id": run_id,
        "state": state,
        "dataset_sha256": dataset_hash,
        "dataset_version": run_meta.get("dataset_version"),
        "environment": run_meta.get("environment"),
        "started_at": run_meta.get("started_at"),
        "finished_at": run_meta.get("finished_at"),
        "selected_test_ids": selected_test_ids,
        "preflight": run_meta.get("preflight"),
        "updated_at": _utc_now(),
    }
    _atomic_write_json(output_dir / f"run_{run_id}_manifest.json", manifest)


def _write_case_csv(
    path: Path,
    scores: list[dict[str, Any]],
    raw: list[dict[str, Any]],
) -> None:
    raw_by_id = {r["test_id"]: r for r in raw}

    generation_metrics = [
        "faithfulness",
        "answer_relevancy",
        "contextual_precision",
        "contextual_recall",
        "answer_correctness",
        "answer_completeness",
    ]

    fields = [
        "test_id", "scenario", "rag_complexity", "status", "error",
        "score_status", "completed", "latency_seconds", "conversation_id",
        "message_id", "language_pass", "intent_pass", "queue_pass",
        "sentiment_pass", "precision_at_3", "recall_at_3", "mrr_at_3",
        "ndcg_at_3", "ticket_exists", "ticket_expected_pass",
        "ticket_count_pass", "ticket_reason_pass",
        "actual_retrieved_references", "ticket_reasons",
    ]
    for metric in generation_metrics:
        fields.extend([f"{metric}_score", f"{metric}_success"])

    temporary = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for score in scores:
            raw_result = raw_by_id[score["test_id"]]
            actual = score.get("actual") or {}
            row: dict[str, Any] = {
                "test_id": score["test_id"],
                "scenario": score["scenario"],
                "rag_complexity": score.get("rag_complexity"),
                "status": raw_result.get("status"),
                "error": raw_result.get("error"),
                "score_status": score.get("score_status"),
                "completed": raw_result.get("completed"),
                "latency_seconds": raw_result.get("latency_seconds"),
                "conversation_id": raw_result.get("conversation_id"),
                "message_id": raw_result.get("message_id"),
                "ticket_exists": score.get("ticket_exists"),
                "actual_retrieved_references": ";".join(
                    str(value or "")
                    for value in actual.get("retrieved_chunk_references", [])
                ),
                "ticket_reasons": ";".join(
                    str(value or "")
                    for value in actual.get("ticket_reasons", [])
                ),
            }

            for field in CLASSIFICATION_FIELDS:
                row[f"{field}_pass"] = (
                    score.get("classification", {}).get(field, {}).get("pass")
                )

            retrieval = score.get("retrieval") or {}
            row["precision_at_3"] = retrieval.get("precision_at_k")
            row["recall_at_3"] = retrieval.get("recall_at_k")
            row["mrr_at_3"] = retrieval.get("mrr_at_k")
            row["ndcg_at_3"] = retrieval.get("ndcg_at_k")

            for column, check_name in (
                ("ticket_expected_pass", "ticket_expected"),
                ("ticket_count_pass", "ticket_count"),
                ("ticket_reason_pass", "ticket_reason"),
            ):
                row[column] = (
                    score.get("workflow", {}).get(check_name, {}).get("pass")
                )

            generation = score.get("generation") or {}
            for metric in generation_metrics:
                metric_result = generation.get(metric) or {}
                row[f"{metric}_score"] = metric_result.get("score")
                row[f"{metric}_success"] = metric_result.get("success")

            writer.writerow(row)

    os.replace(temporary, path)


def run_live(
    dataset_path: str | Path,
    output_dir: str | Path,
    test_ids: list[str] | None = None,
    limit: int | None = None,
    run_id: str | None = None,
    resume: bool = False,
    delay_seconds: float | None = None,
    batch_size: int = 10,
) -> dict[str, Any]:
    """Run live cases sequentially with per-case durable checkpoints.

    `batch_size` controls progress/checkpoint logging only. Every individual
    case is persisted immediately, so a process interruption does not lose the
    completed cases inside a batch.
    """
    dataset_path = Path(dataset_path)
    dataset = load_dataset(dataset_path)
    config = check_live_config()

    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive integer when supplied.")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    if delay_seconds is None:
        delay_seconds = float(os.getenv("EVAL_DELAY_SECONDS", "30"))
    if delay_seconds < 0:
        raise ValueError("delay_seconds cannot be negative.")

    if run_id is None:
        if resume:
            raise ValueError("--resume requires the original --run-id.")
        run_id = str(uuid.uuid4())
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", run_id):
        raise ValueError(
            "run_id may contain only letters, numbers, periods, underscores and hyphens."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_hash = _dataset_sha256(dataset_path, dataset)

    cases = list(dataset["cases"])
    if test_ids:
        requested = set(test_ids)
        known_ids = {case["test_id"] for case in cases}
        unknown = requested - known_ids
        if unknown:
            raise ValueError(f"Unknown test IDs: {sorted(unknown)}")
        # Keep dataset order regardless of the order supplied on the CLI.
        cases = [case for case in cases if case["test_id"] in requested]
    if limit is not None:
        cases = cases[:limit]

    if not cases:
        raise ValueError("No test cases were selected.")

    selected_test_ids = [case["test_id"] for case in cases]
    checkpoint_path = output_dir / f"run_{run_id}_checkpoint.json"

    db = SupabaseRest(
        config["supabase_url"],
        config["service_role_key"],
    )
    observer = LangfuseReporter()

    try:
        preflight_result = preflight(
            db,
            dataset,
            customer_id=config["customer_id"],
        )

        if resume:
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Cannot resume: checkpoint not found: {checkpoint_path}"
                )
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))

            if checkpoint.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                raise LiveRunConfigurationError(
                    "Checkpoint schema version is incompatible with this runner."
                )
            if checkpoint.get("run_id") != run_id:
                raise LiveRunConfigurationError("Checkpoint run_id mismatch.")
            if checkpoint.get("dataset_sha256") != dataset_hash:
                raise LiveRunConfigurationError(
                    "Dataset file changed since this run started. "
                    "Resume blocked to protect benchmark reproducibility."
                )
            if checkpoint.get("selected_test_ids") != selected_test_ids:
                raise LiveRunConfigurationError(
                    "Selected test IDs differ from the original run. "
                    "Resume with the same dataset selection."
                )

            run_meta = checkpoint["run"]
            run_meta["preflight"] = preflight_result
            run_meta.setdefault(
                "selected_scenario_counts",
                {
                    scenario: sum(case.get("scenario") == scenario for case in cases)
                    for scenario in sorted({case.get("scenario", "unknown") for case in cases})
                },
            )
            raw_results_by_id = checkpoint.get("raw_results_by_id", {})
            case_scores_by_id = checkpoint.get("case_scores_by_id", {})
            execution_attempts = checkpoint.get("execution_attempts", [])

            # Any attempt left in `running` state belongs to a process that
            # stopped before persisting its outcome. Keep that history explicit.
            for attempt in execution_attempts:
                if attempt.get("status") == "running":
                    attempt.update({
                        "status": "interrupted",
                        "finished_at": _utc_now(),
                        "error": "Process stopped before the attempt outcome was persisted; next attempt will reconcile the existing message.",
                    })

            print(
                f"Resuming run {run_id}: "
                f"{sum(1 for x in raw_results_by_id.values() if x.get('status') == 'completed')} "
                "completed cases already saved."
            )
            _persist_run_state(
                output_dir, run_id, run_meta, dataset_hash,
                selected_test_ids, raw_results_by_id, case_scores_by_id,
                execution_attempts, state="running",
            )
        else:
            if checkpoint_path.exists():
                raise FileExistsError(
                    f"Checkpoint already exists: {checkpoint_path}. "
                    "Use resume=True with this run ID or choose a new run ID."
                )

            run_meta = {
                "run_id": run_id,
                "started_at": _utc_now(),
                "dataset_version": dataset.get("dataset_version"),
                "dataset_sha256": dataset_hash,
                "environment": "staging",
                "preflight": preflight_result,
                "selected_test_ids": selected_test_ids,
                "selected_scenario_counts": {
                    scenario: sum(case.get("scenario") == scenario for case in cases)
                    for scenario in sorted({case.get("scenario", "unknown") for case in cases})
                },
                "execution_concurrency": 1,
                "delay_seconds": delay_seconds,
                "batch_size": batch_size,
                "generation_scoring": "offline_after_execution",
            }
            raw_results_by_id: dict[str, dict[str, Any]] = {}
            case_scores_by_id: dict[str, dict[str, Any]] = {}
            execution_attempts: list[dict[str, Any]] = []

            _persist_run_state(
                output_dir,
                run_id,
                run_meta,
                dataset_hash,
                selected_test_ids,
                raw_results_by_id,
                case_scores_by_id,
                execution_attempts,
                state="running",
            )

        timeout_seconds = int(os.getenv("EVAL_POLL_TIMEOUT_SECONDS", "180"))
        poll_seconds = float(os.getenv("EVAL_POLL_INTERVAL_SECONDS", "2"))
        settle_seconds = float(os.getenv("EVAL_SETTLE_SECONDS", "5"))

        for index, case in enumerate(cases, start=1):
            test_id = case["test_id"]
            previous = raw_results_by_id.get(test_id)

            if previous and previous.get("status") == "completed":
                print(f"[{index}/{len(cases)}] Skipping {test_id}: completed result already saved.")
                continue

            prior_attempts = sum(
                1 for attempt in execution_attempts
                if attempt.get("test_id") == test_id
            )
            attempt_record: dict[str, Any] = {
                "run_id": run_id,
                "test_id": test_id,
                "attempt_number": prior_attempts + 1,
                "attempt_id": str(uuid.uuid4()),
                "status": "running",
                "started_at": _utc_now(),
                "finished_at": None,
                "error": None,
                "conversation_id": None,
                "message_id": None,
            }
            execution_attempts.append(attempt_record)

            # Persist the running state before touching Supabase. If Python is
            # interrupted, resume will reconcile the stable external message ID.
            raw_results_by_id[test_id] = {
                "run_id": run_id,
                "test_id": test_id,
                "status": "running",
                "completed": False,
                "attempt_id": attempt_record["attempt_id"],
                "started_at": attempt_record["started_at"],
                "raw": {},
            }
            _persist_run_state(
                output_dir, run_id, run_meta, dataset_hash,
                selected_test_ids, raw_results_by_id, case_scores_by_id,
                execution_attempts, state="running",
            )

            print(
                f"[{index}/{len(cases)}] Running {test_id} "
                f"({case['scenario']}) — attempt {attempt_record['attempt_number']}"
            )

            raw = _run_single_case(
                db,
                case,
                config["customer_id"],
                config["channel"],
                run_id,
                timeout_seconds,
                poll_seconds,
                settle_seconds,
            )
            raw["attempt_id"] = attempt_record["attempt_id"]

            try:
                scored = _evaluate_case(case, raw)
            except Exception as exc:
                # Keep the live execution status intact. Scoring is a separate
                # concern and can be repaired/re-run from the saved raw result.
                scored = _error_score(case, _describe(exc))
                scored["score_status"] = "error"
                scored["score_error"] = _describe(exc)
                scored["execution_status"] = raw.get("status")

            raw_results_by_id[test_id] = raw
            case_scores_by_id[test_id] = scored

            attempt_record.update({
                "status": raw.get("status"),
                "finished_at": raw.get("finished_at") or _utc_now(),
                "error": raw.get("error"),
                "conversation_id": raw.get("conversation_id"),
                "message_id": raw.get("message_id"),
                "latency_seconds": raw.get("latency_seconds"),
                "reused_existing_message": raw.get("reused_existing_message", False),
            })

            # Persist every case immediately. No waiting for the ten-case batch.
            _persist_run_state(
                output_dir, run_id, run_meta, dataset_hash,
                selected_test_ids, raw_results_by_id, case_scores_by_id,
                execution_attempts, state="running",
            )

            if raw.get("status") == "completed":
                try:
                    observer.record_case(case, raw, scored)
                except Exception as exc:
                    print(f"    warning: tracing failed: {_describe(exc)}")

            print(
                f"    status={raw['status']} "
                f"latency={raw.get('latency_seconds')}s "
                f"score_status={scored.get('score_status')}"
            )

            if index % batch_size == 0 or index == len(cases):
                print(
                    f"    checkpoint saved — batch boundary at case "
                    f"{index}/{len(cases)}"
                )

            # Apply pacing between selected cases, not before the first or
            # after the last. Completed cases skipped during resume are not
            # needlessly delayed.
            has_later_unfinished = any(
                not (
                    raw_results_by_id.get(later["test_id"])
                    and raw_results_by_id[later["test_id"]].get("status") == "completed"
                )
                for later in cases[index:]
            )
            if delay_seconds > 0 and has_later_unfinished:
                print(f"    pacing: waiting {delay_seconds:g}s before the next case")
                time.sleep(delay_seconds)

        # Build final exports from the authoritative checkpoint state.
        ordered_raw = _ordered_values(selected_test_ids, raw_results_by_id)
        ordered_scores = _ordered_values(selected_test_ids, case_scores_by_id)

        run_meta["finished_at"] = _utc_now()
        summary = _build_summary(
            ordered_scores,
            ordered_raw,
            run_meta,
            selected_case_count=len(selected_test_ids),
            execution_attempts=execution_attempts,
        )
        summary["preflight"] = preflight_result

        full = {
            "summary": summary,
            "case_scores": ordered_scores,
            "raw_results": ordered_raw,
            "execution_attempts": execution_attempts,
        }

        all_cases_completed = all(
            raw_results_by_id.get(test_id, {}).get("status") == "completed"
            for test_id in selected_test_ids
        )
        final_checkpoint_state = (
            "completed" if all_cases_completed else "finished_with_incomplete_cases"
        )
        _persist_run_state(
            output_dir, run_id, run_meta, dataset_hash,
            selected_test_ids, raw_results_by_id, case_scores_by_id,
            execution_attempts, state=final_checkpoint_state,
        )
        _atomic_write_json(output_dir / f"run_{run_id}.json", full)
        _atomic_write_json(output_dir / "latest_summary.json", summary)
        _write_case_csv(
            output_dir / "latest_case_results.csv",
            ordered_scores,
            ordered_raw,
        )

        observer.flush()
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        return summary

    finally:
        try:
            observer.flush()
        finally:
            db.close()