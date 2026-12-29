"""Re-score saved answers with DeepEval and write deepeval_report.json.

Put this file next to the three run_*_case_results.jsonl files and the golden
dataset, then:
    pip install deepeval==4.3.7 groq
    set GROQ_API_KEY and DEEPEVAL_MODEL
    python deepeval_generation.py --selftest   (check the judge first)
    python deepeval_generation.py --only N06 N10 N19 N25   (short trial)
    python deepeval_generation.py

Run it again after a quota stop or an error: finished metrics are reused.
The Groq judge below comes from generation_eval.py.
"""
from __future__ import annotations

import asyncio
import glob
import hashlib
import json
import logging
import os
import re
import sys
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

METRICS = ("faithfulness", "answer_correctness", "answer_completeness")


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


CORRECTNESS_STEPS = [
    "Check each sentence of ACTUAL_OUTPUT separately against CONTEXT and EXPECTED_OUTPUT.",
    "CONTEXT says what each identifier, number and status is. Check that "
    "ACTUAL_OUTPUT uses each one with exactly that meaning.",
    "A serious error is: a contradiction, a value used with the wrong meaning, or "
    "a company rule, procedure, contact detail, promise or past event that "
    "neither CONTEXT nor EXPECTED_OUTPUT states. Any serious error means a score "
    "of 5 or lower, even if the rest is right.",
    "Do not penalize greetings, sign-offs, or repeating the problem the customer "
    "described in INPUT.",
    "Do not penalize omissions; they are measured by completeness.",
]

COMPLETENESS_STEPS = [
    "List every essential fact, instruction, condition and next step in EXPECTED_OUTPUT.",
    "For each one, check that ACTUAL_OUTPUT really says it. Never give credit for "
    "content that is not written in ACTUAL_OUTPUT.",
    "Penalize each missing or partly covered item.",
    "Accept paraphrases. Do not reward extra content.",
]


def build_metric(name, judge):
    from deepeval.metrics import FaithfulnessMetric, GEval
    from deepeval.test_case import SingleTurnParams as P

    if name == "faithfulness":
        # True: a claim the context does not support no longer passes.
        return FaithfulnessMetric(model=judge, include_reason=True, async_mode=False,
                                  penalize_ambiguous_claims=True)
    if name == "answer_correctness":
        return GEval(name="Answer Correctness", model=judge, async_mode=False,
                     evaluation_steps=CORRECTNESS_STEPS,
                     evaluation_params=[P.INPUT, P.ACTUAL_OUTPUT,
                                        P.EXPECTED_OUTPUT, P.CONTEXT])
    return GEval(name="Answer Completeness", model=judge, async_mode=False,
                 evaluation_steps=COMPLETENESS_STEPS,
                 evaluation_params=[P.INPUT, P.ACTUAL_OUTPUT, P.EXPECTED_OUTPUT])


def check_verdicts(metric):
    """DeepEval scores only the verdicts returned, and scores none of them as 1."""
    if not metric.claims or len(metric.verdicts) != len(metric.claims):
        raise ValueError(f"judge returned {len(metric.verdicts)} verdicts "
                         f"for {len(metric.claims)} claims")


def selftest(judge):
    """Give the real judge one true answer and one with invented facts."""
    from deepeval.test_case import LLMTestCase

    context = DATABASE_CONTEXT
    expected = "Your order ZEN-10001 is shipped. The tracking number is TRK-TN-001."
    answers = {
        "true answer": expected,
        "false answer": expected + " Email us at help@example.com. "
                        "We have already refunded you 50 TND.",
    }
    for label, answer in answers.items():
        test_case = LLMTestCase(
            input="Where is my order?", actual_output=answer, expected_output=expected,
            retrieval_context=context, context=context)
        for name in ("faithfulness", "answer_correctness"):
            metric = build_metric(name, judge)
            metric.measure(test_case)
            if name == "faithfulness":
                check_verdicts(metric)
            print(label, name, round(metric.score, 2))


def load_cases(folder):
    runs = sorted(glob.glob(os.path.join(folder, "run_*_case_results.jsonl")))
    if len(runs) != 3:
        sys.exit(f"Expected 3 run files, found {len(runs)}.")
    path = os.path.join(folder, "customer_support_eval_dataset_v2.json")
    with open(path, encoding="utf-8") as f:
        golden = {c["test_id"]: c for c in json.load(f)["cases"]}
    cases = {}
    for run_file in runs:
        with open(run_file, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                test_id = row["test_id"]
                if test_id in cases:
                    sys.exit(f"{test_id} appears twice in the run files.")
                raw = row["raw_result"]["raw"]
                cases[test_id] = {
                    "test_id": test_id,
                    "question": golden[test_id]["message"],
                    "ai_answer": raw["ai_response"],
                    "expected_answer": golden[test_id]["generation_expected"]["reference_answer"],
                    "chunks": [c["content"] for c in raw["retrieved_chunks"]],
                    "customer_context": DATABASE_CONTEXT,
                }
    return [cases[k] for k in sorted(cases)]


def fingerprint(case, model):
    blob = json.dumps(["v2", case, model, CORRECTNESS_STEPS, COMPLETENESS_STEPS],
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def aggregate(results):
    summary = {"questions_total": len(results)}
    for name in METRICS:
        scores = [r["metrics"][name]["score"] for r in results if name in r["metrics"]]
        summary[name] = round(sum(scores) / len(scores), 4) if scores else None
        summary[f"{name}_scored"] = len(scores)
    summary["complete"] = all(summary[f"{n}_scored"] == len(results) for n in METRICS)
    return summary


def save(path, results, model):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"judge_model": model, "results": results,
                   "global_metrics": aggregate(results)},
                  f, ensure_ascii=False, indent=2)
    os.replace(path + ".tmp", path)


def evaluate(cases, judge, model, output, delay):
    from deepeval.test_case import LLMTestCase

    previous = {}
    if os.path.exists(output):
        with open(output, encoding="utf-8") as f:
            previous = {r["fingerprint"]: r for r in json.load(f)["results"]}
    results = []
    for case in cases:
        key = fingerprint(case, model)
        results.append(previous.get(key) or
                       {**case, "fingerprint": key, "metrics": {}, "errors": {}})

    for result in results:
        context = result["chunks"] + result["customer_context"]
        test_case = LLMTestCase(
            input=result["question"], actual_output=result["ai_answer"],
            expected_output=result["expected_answer"],
            retrieval_context=context, context=context)
        for name in METRICS:
            if name in result["metrics"]:
                continue
            try:
                metric = build_metric(name, judge)
                metric.measure(test_case)
                if name == "faithfulness":
                    check_verdicts(metric)
                entry = {"score": float(metric.score), "reason": metric.reason}
                if name == "faithfulness":
                    entry["claims"] = list(metric.claims)
                    entry["verdicts"] = [v.model_dump(mode="json") for v in metric.verdicts]
                result["metrics"][name] = entry
                result["errors"].pop(name, None)
                print(result["test_id"], name, round(entry["score"], 2))
            except Exception as exc:
                result["errors"][name] = f"{type(exc).__name__}: {exc}"[:500]
                print(result["test_id"], name, "ERROR", _classify_error(exc))
            save(output, results, model)
            if judge.daily_quota_error:
                print("Daily quota used up. Run the script again later.")
                return aggregate(results)
            time.sleep(delay)
    return aggregate(results)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    from dotenv import find_dotenv, load_dotenv

    env_file = find_dotenv(usecwd=True)  # this folder or the nearest parent
    load_dotenv(env_file)
    print(f".env file used: {env_file or 'none found'}")
    model = os.getenv("DEEPEVAL_MODEL")
    if not model:
        sys.exit("DEEPEVAL_MODEL is missing from the environment.")
    if "--selftest" in sys.argv:
        selftest(GroqJudge(model=model))
        return
    cases, report = load_cases(here), "deepeval_report.json"
    if "--only" in sys.argv:  # short trial, e.g. --only N06 N10
        wanted = set(sys.argv[sys.argv.index("--only") + 1:])
        unknown = wanted - {c["test_id"] for c in cases}
        if unknown or not wanted:
            sys.exit(f"Unknown or missing test ids: {sorted(unknown)}")
        cases = [c for c in cases if c["test_id"] in wanted]
        report = "pilot_report.json"
    summary = evaluate(cases, GroqJudge(model=model), model,
                       os.path.join(here, report),
                       float(os.getenv("EVAL_JUDGE_METRIC_DELAY_SECONDS", "3")))
    print(json.dumps(summary, indent=2))
    if not summary["complete"]:
        print("INCOMPLETE: run again before reporting these numbers.")


if __name__ == "__main__":
    main()