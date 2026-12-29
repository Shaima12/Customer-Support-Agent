from __future__ import annotations

import os
from typing import Any


class LangfuseReporter:
    """Optional Langfuse v5 trace sink for the external evaluation runner.

    This traces the evaluation harness and persisted outputs. It does not magically
    instrument internal n8n nodes; workflow events must be recorded by n8n separately.
    """
    def __init__(self) -> None:
        self.client = None
        enabled = os.getenv("EVAL_ENABLE_LANGFUSE", "true").strip().lower()
        if enabled in {"0", "false", "no", "off"}:
            return
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            from langfuse import get_client
            self.client = get_client()

    def record_case(self, case: dict[str, Any], raw_result: dict[str, Any], score: dict[str, Any]) -> None:
        if not self.client:
            return
        # Do not send customer names, emails, phone numbers, or unrestricted chat history.
        safe_input = {"test_id": case["test_id"], "scenario": case["scenario"], "message": case["message"]}
        safe_output = {
            "conversation_id": raw_result.get("conversation_id"),
            "message_id": raw_result.get("message_id"),
            "completed": raw_result.get("completed"),
            "latency_seconds": raw_result.get("latency_seconds"),
            "classification": score.get("classification"),
            "retrieval": score.get("retrieval"),
            "workflow": score.get("workflow"),
            "rag_confidence": score.get("actual", {}).get("rag_confidence"),
            "rag_confidence_threshold": score.get("actual", {}).get("rag_confidence_threshold"),
        }
        from langfuse import propagate_attributes
        with self.client.start_as_current_observation(
            as_type="span",
            name=f"evaluation-{case['test_id']}",
            input=safe_input,
        ) as span:
            # Group all test traces under one evaluation run, while preserving case-level filters.
            with propagate_attributes(
                session_id=raw_result.get("run_id"),
                tags=["evaluation", case["scenario"]],
                metadata={
                    "test_id": case["test_id"],
                    "scenario": case["scenario"],
                    "rag_complexity": case.get("rag_complexity") or "not_applicable",
                },
                environment="staging",
            ):
                span.update(output=safe_output)
                # Attach deterministic numeric scores to the trace for filtering/comparison.
                numeric_scores = {}
                for field, check in score.get("classification", {}).items():
                    if check.get("pass") is not None:
                        numeric_scores[f"classification_{field}_exact_match"] = 1.0 if check["pass"] else 0.0
                retrieval = score.get("retrieval") or {}
                for metric_name in ("precision_at_k", "recall_at_k", "mrr_at_k", "ndcg_at_k"):
                    value = retrieval.get(metric_name)
                    if isinstance(value, (int, float)) and value == value:
                        numeric_scores[metric_name] = float(value)
                for metric_name, value in numeric_scores.items():
                    span.score(name=metric_name, value=value, data_type="NUMERIC")
                for metric_name, check in score.get("workflow", {}).items():
                    if check.get("pass") is not None:
                        span.score(name=f"workflow_{metric_name}_pass", value=1.0 if check["pass"] else 0.0, data_type="NUMERIC")
                for metric_name, result in (score.get("generation") or {}).items():
                    value = result.get("score") if isinstance(result, dict) else None
                    if isinstance(value, (int, float)) and value == value:
                        span.score(name=f"generation_{metric_name}", value=float(value), data_type="NUMERIC")

    def flush(self) -> None:
        if self.client:
            self.client.flush()
