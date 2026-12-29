from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable

from deepeval.models import DeepEvalBaseLLM
from groq import APIConnectionError, APITimeoutError, AsyncGroq, Groq, Timeout
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Keep this shared benchmark fixture: the 50 non-order-failure cases refer to
# the same evaluation customer and order. Do not use it to alter RAG retrieval
# diagnostics; it is evidence available to the answer generator.
DATABASE_CONTEXT = [
    "Customer name: Dhouha Ichaoui",
    "Order number: ZEN-10001",
    "Order status: shipped",
    "Order amount: 189.90 TND",
    "Tracking number: TRK-TN-001",
    "Expected delivery date: Not available",
    "Delivered date: Not available",
]

GENERATION_METRICS = (
    "faithfulness",
    "answer_correctness",
    "answer_completeness",
    "answer_relevancy",
    "contextual_precision",
    "contextual_recall",
)


# Retry strategy: GroqJudge's loop is the ONLY retry layer. SDK retries are off.
# Stacked, each judge call could send (1 + 2 SDK) * (1 + 3 judge) = 12 requests.
SDK_MAX_RETRIES = 0
REQUEST_TIMEOUT_SECONDS = 60.0
CONNECT_TIMEOUT_SECONDS = 5.0
# A longer server-requested wait is not retried here; the metric stays pending.
MAX_RETRY_WAIT_SECONDS = 120.0

DAILY_QUOTA_EXHAUSTED = "daily_quota_exhausted"

# Groq sends code "rate_limit_exceeded" for per-minute AND per-day limits, so
# only the per-day wording identifies an exhausted daily quota.
_DAILY_QUOTA_RE = re.compile(
    r"(?:requests|tokens) per day(?: \((?:RPD|TPD)\))?|\((?:RPD|TPD)\)", re.IGNORECASE
)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
_ERROR_LABELS = {
    "rate_limit": "temporary rate limit",
    "timeout": "request timeout",
    "connection_error": "connection error",
    "server_error": "Groq server error",
    "evaluation_error": "evaluation error",
}


class DailyQuotaExhausted(RuntimeError):
    """A Groq per-day quota (RPD or TPD) is used up, so the work must be deferred."""


def _status_code(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status


def _daily_quota_marker(exc: Exception) -> str | None:
    """Return the per-day wording found in a 429 response, otherwise None."""
    if _status_code(exc) != 429:
        return None
    match = _DAILY_QUOTA_RE.search(f"{getattr(exc, 'body', None)} {exc}")
    return match.group(0) if match else None


def _parse_wait_seconds(raw: str) -> float | None:
    """Parse '7', '7.66s', '2m59.56s' or an HTTP date. None means invalid."""
    value = raw.strip().lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return float(value)
    if re.fullmatch(r"(?:\d+(?:\.\d+)?(?:ms|h|m|s))+", value):
        return sum(float(n) * _UNIT_SECONDS[u] for n, u in _DURATION_PART_RE.findall(value))
    try:
        when = parsedate_to_datetime(raw.strip())
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max((when - datetime.now(timezone.utc)).total_seconds(), 0.0)


def _retry_delay(exc: Exception, attempt: int) -> float | str | None:
    """Decide what to do after a failed judge request.

    float: transient error, wait this many seconds and retry.
    None: do not retry.
    DAILY_QUOTA_EXHAUSTED: stop all judge requests and defer.
    """
    if _daily_quota_marker(exc):
        return DAILY_QUOTA_EXHAUSTED

    backoff = min(2.0 ** attempt, 30.0)
    if isinstance(exc, APIConnectionError):  # includes APITimeoutError
        return backoff
    status = _status_code(exc)
    if status not in (408, 429) and not (isinstance(status, int) and 500 <= status < 600):
        return None

    headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
    header_names = ["retry-after"]
    if status == 429:
        header_names.append("x-ratelimit-reset-tokens")
    for header_name in header_names:
        raw = headers.get(header_name) or headers.get(header_name.title())
        seconds = _parse_wait_seconds(str(raw)) if raw else None
        if seconds is None:
            continue
        if seconds > MAX_RETRY_WAIT_SECONDS:
            return None  # retrying sooner than asked would only fail again
        return max(seconds, 1.0)

    return backoff


def _classify_error(exc: Exception) -> str:
    if isinstance(exc, APITimeoutError):
        return "timeout"
    if isinstance(exc, APIConnectionError):
        return "connection_error"
    status = _status_code(exc)
    if status == 408:
        return "timeout"
    if status == 429:
        return "rate_limit"
    if isinstance(status, int) and 500 <= status < 600:
        return "server_error"
    return "evaluation_error"


class GroqJudge(DeepEvalBaseLLM):
    """Groq-backed LLM judge for DeepEval with bounded transient-error retries."""

    def __init__(
        self,
        model: str,
        max_retries: int = 3,
        timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
    ):
        self.model_name = model
        self.max_retries = max(0, int(max_retries))
        self.timeout_seconds = float(timeout_seconds)
        self.request_count = 0  # every HTTP request sent, retries included
        self.daily_quota_error: str | None = None
        super().__init__(model=model)  # calls load_model(), so set fields first

    def load_model(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is missing from the environment.")
        client_options: dict[str, Any] = {
            "api_key": api_key,
            "max_retries": SDK_MAX_RETRIES,
            "timeout": Timeout(self.timeout_seconds, connect=CONNECT_TIMEOUT_SECONDS),
        }
        self.async_client = AsyncGroq(**client_options)
        return Groq(**client_options)

    def _count_request(self) -> None:
        """Block further requests once a daily quota is known to be exhausted."""
        if self.daily_quota_error:
            raise DailyQuotaExhausted(self.daily_quota_error)
        self.request_count += 1

    def _delay_or_raise(self, exc: Exception, attempt: int) -> float:
        delay = _retry_delay(exc, attempt)
        if delay == DAILY_QUOTA_EXHAUSTED:
            self.daily_quota_error = f"{type(exc).__name__}: {exc}"[:1000]
            logger.error(
                "Groq daily quota exhausted (%s, model=%s); no further judge requests.",
                _daily_quota_marker(exc),
                self.model_name,
            )
            raise DailyQuotaExhausted(self.daily_quota_error) from exc
        if delay is None or attempt >= self.max_retries:
            raise exc
        logger.warning(
            "Groq %s (status=%s); retry %d/%d in %.1fs",
            _ERROR_LABELS[_classify_error(exc)],
            _status_code(exc),
            attempt + 1,
            self.max_retries,
            delay,
        )
        return delay

    def get_model_name(self) -> str:
        return f"Groq: {self.model_name}"

    @staticmethod
    def _prepare_prompt(prompt: str, schema: type[BaseModel] | None) -> str:
        if schema is None:
            return prompt
        if hasattr(schema, "model_json_schema"):
            schema_definition = schema.model_json_schema()
        else:
            schema_definition = schema.schema()
        return (
            f"{prompt}\n\n"
            "Return a valid JSON object matching this exact schema:\n"
            f"{json.dumps(schema_definition)}"
        )

    @staticmethod
    def _parse_response(content: str, schema: type[BaseModel] | None):
        if schema is None:
            return content
        try:
            if hasattr(schema, "model_validate_json"):
                return schema.model_validate_json(content)
            return schema.parse_raw(content)
        except Exception as exc:
            raise ValueError(
                f"Groq returned JSON that does not match {schema.__name__}: {content[:500]}"
            ) from exc

    @staticmethod
    def _request_kwargs(model: str, prepared_prompt: str, schema: type[BaseModel] | None):
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prepared_prompt}],
            "temperature": 0,
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> str | BaseModel:
        prepared_prompt = self._prepare_prompt(prompt, schema)
        kwargs = self._request_kwargs(self.model_name, prepared_prompt, schema)
        for attempt in range(self.max_retries + 1):
            self._count_request()
            try:
                response = self.model.chat.completions.create(**kwargs)
                content = response.choices[0].message.content
                if not content:
                    raise RuntimeError("Groq returned an empty response.")
                return self._parse_response(content, schema)
            except Exception as exc:
                time.sleep(self._delay_or_raise(exc, attempt))
        raise RuntimeError("Groq judge exhausted retries.")

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        prepared_prompt = self._prepare_prompt(prompt, schema)
        kwargs = self._request_kwargs(self.model_name, prepared_prompt, schema)
        for attempt in range(self.max_retries + 1):
            self._count_request()
            try:
                response = await self.async_client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content
                if not content:
                    raise RuntimeError("Groq returned an empty response.")
                return self._parse_response(content, schema)
            except Exception as exc:
                await asyncio.sleep(self._delay_or_raise(exc, attempt))
        raise RuntimeError("Groq judge exhausted retries.")


def _result(
    status: str,
    *,
    score: float | None = None,
    reason: str | None = None,
    success: bool | None = None,
    error: str | None = None,
    error_type: str | None = None,
    attempts: int = 0,
    duration_seconds: float = 0.0,
) -> dict[str, Any]:
    """Single shape for completed, error and deferred metric records."""
    return {
        "status": status,
        "score": score,
        "reason": reason,
        "success": success,
        "error": error,
        "error_type": error_type,
        "attempts": attempts,
        "duration_seconds": duration_seconds,
    }


def _metric_result(metric: Any) -> dict[str, Any]:
    score = metric.score
    return _result(
        "completed",
        score=float(score) if score is not None else None,
        reason=metric.reason,
        success=metric.success,
    )


def evaluate_generation_with_deepeval(
    question: str,
    actual_answer: str,
    reference_answer: str,
    retrieval_context: list[str],
    model: str | None = None,
    metrics_to_run: list[str] | None = None,
    metric_delay_seconds: float | None = None,
) -> dict[str, Any]:
    """Evaluate one saved answer with six sequential, independently persisted metrics.

    Existing shared customer/order fixture is intentionally retained. The three
    resume-priority metrics are faithfulness, answer correctness and answer
    completeness. The other three remain available as diagnostics.
    """
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        FaithfulnessMetric,
        GEval,
    )
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    judge_model = model or os.getenv("DEEPEVAL_MODEL")
    if not judge_model:
        raise RuntimeError("DEEPEVAL_MODEL is missing from the environment.")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not isinstance(actual_answer, str) or not actual_answer.strip():
        raise ValueError("actual_answer must be a non-empty string.")

    if not isinstance(reference_answer, str) or not reference_answer.strip():
        raise ValueError("reference_answer must be a non-empty string.")

    if not isinstance(retrieval_context, list):
        raise ValueError("retrieval_context must be a list of strings.")


    requested = list(
    GENERATION_METRICS if metrics_to_run is None else metrics_to_run
    )
    if not requested:
        raise ValueError("At least one generation metric must be requested.")

    if len(requested) != len(set(requested)):
        raise ValueError("Duplicate generation metrics were requested.")
    unknown = sorted(set(requested) - set(GENERATION_METRICS))
    if unknown:
        raise ValueError(f"Unknown generation metrics requested: {unknown}")

    judge = GroqJudge(model=judge_model)
    rag_context = [item for item in retrieval_context if isinstance(item, str) and item.strip()]
    combined_context = rag_context + DATABASE_CONTEXT

    # Faithfulness evaluates against every evidence source available to the
    # generator: retrieved FAQ chunks plus the fixed customer/order fixture.
    grounding_test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=reference_answer,
        retrieval_context=combined_context,
        context=combined_context,
    )
    # Contextual Precision is specifically a RAG ranking diagnostic: only the
    # ordered chunks returned by the retriever are supplied here.
    rag_test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=reference_answer,
        retrieval_context=rag_context,
    )
    # Per the agreed benchmark design, Contextual Recall sees the combined
    # evidence fixture; the fixed database fixture must not be removed.
    contextual_recall_test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=reference_answer,
        retrieval_context=combined_context,
    )
    correctness_test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=reference_answer,
        context=combined_context,
    )
    completeness_test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=reference_answer,
    )

    metrics: dict[str, tuple[Any, Any]] = {
        "faithfulness": (
            FaithfulnessMetric(model=judge, include_reason=True, async_mode=False),
            grounding_test_case,
        ),
        "answer_correctness": (
            GEval(
                name="Customer Support Answer Correctness",
                evaluation_steps=[
                    "Identify the customer's request from INPUT.",
                    "Compare ACTUAL_OUTPUT with EXPECTED_OUTPUT and the supplied CONTEXT.",
                    "Judge factual accuracy and consistency, not lexical similarity.",
                    "Accept paraphrases and equivalent wording when the meaning is correct.",
                    "Penalize material factual errors, contradictions, invented order statuses, tracking numbers, amounts, dates, delivery promises, return policies, or product information.",
                    "Do not heavily penalize omitted secondary details here; omissions of required information are evaluated by Answer Completeness.",
                ],
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT,
                    SingleTurnParams.CONTEXT,
                ],
                model=judge,
                threshold=0.5,
                async_mode=False,
            ),
            correctness_test_case,
        ),
        "answer_completeness": (
            GEval(
                name="Customer Support Answer Completeness",
                evaluation_steps=[
                    "Identify every essential fact, instruction, condition, and next step required to answer INPUT from EXPECTED_OUTPUT.",
                    "Check whether ACTUAL_OUTPUT covers each essential item clearly enough for the customer to act.",
                    "Penalize missing important steps, eligibility conditions, exceptions, or requested sub-answers.",
                    "Accept semantically equivalent wording; exact phrase matching is not required.",
                    "Do not invent requirements that are absent from EXPECTED_OUTPUT and do not reward irrelevant extra content.",
                ],
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT,
                ],
                model=judge,
                threshold=0.5,
                async_mode=False,
            ),
            completeness_test_case,
        ),
        "answer_relevancy": (
            AnswerRelevancyMetric(model=judge, include_reason=True, async_mode=False),
            rag_test_case,
        ),
        "contextual_precision": (
            ContextualPrecisionMetric(model=judge, include_reason=True, async_mode=False),
            rag_test_case,
        ),
        "contextual_recall": (
            ContextualRecallMetric(model=judge, include_reason=True, async_mode=False),
            contextual_recall_test_case,
        ),
    }

    if metric_delay_seconds is None:
        metric_delay_seconds = float(os.getenv("EVAL_JUDGE_METRIC_DELAY_SECONDS", "3"))
    if metric_delay_seconds < 0:
        raise ValueError("metric_delay_seconds cannot be negative.")

    results: dict[str, Any] = {}
    quota_metric: str | None = None
    for index, name in enumerate(requested):
        if judge.daily_quota_error:
            skipped = f"Not attempted: Groq daily quota was exhausted during '{quota_metric}'."
            results[name] = _result(
                "deferred", reason=skipped, error=skipped, error_type=DAILY_QUOTA_EXHAUSTED
            )
            continue

        metric, test_case = metrics[name]
        requests_before = judge.request_count
        started = time.monotonic()
        try:
            metric.measure(test_case)
            result = _metric_result(metric)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:1000]
            if judge.daily_quota_error:
                quota_metric = name
                result = _result(
                    "deferred",
                    reason="Groq daily quota exhausted; retry after it replenishes.",
                    error=error,
                    error_type=DAILY_QUOTA_EXHAUSTED,
                )
                logger.error("Metric '%s' and any remaining metrics are deferred.", name)
            else:
                error_type = _classify_error(exc)
                result = _result("error", error=error, error_type=error_type)
                # No message text here: it can contain prompt or customer data.
                logger.error(
                    "Metric '%s' failed: %s (%s, status=%s)",
                    name,
                    _ERROR_LABELS[error_type],
                    type(exc).__name__,
                    _status_code(exc),
                )
        result["attempts"] = judge.request_count - requests_before
        result["duration_seconds"] = round(time.monotonic() - started, 3)
        results[name] = result

        if metric_delay_seconds and index < len(requested) - 1 and not judge.daily_quota_error:
            time.sleep(metric_delay_seconds)

    return results