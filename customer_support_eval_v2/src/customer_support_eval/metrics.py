from __future__ import annotations

import math
from typing import Any, Iterable


def retrieval_metrics(retrieved_ids: Iterable[str], gold_items: list[dict[str, Any]], k: int = 3) -> dict[str, float | int]:
    """Compute deterministic IR metrics over ranked chunk IDs.

    Precision@k uses k as the denominator (unreturned positions count as misses).
    Recall@k divides by the number of gold relevant chunks.
    nDCG@k uses graded relevance from the gold set.
    """
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer.")

    ranked = list(dict.fromkeys(retrieved_ids))[:k]
    gold_grades = {x["chunk_id"]: int(x.get("relevance_grade", 1)) for x in gold_items}
    gold_ids = set(gold_grades)
    if not gold_ids:
        return {"precision_at_k": math.nan, "recall_at_k": math.nan, "hit_at_k": math.nan,
                "mrr_at_k": math.nan, "ndcg_at_k": math.nan, "hits": 0,
                "gold_count": 0, "retrieved_count": len(ranked)}

    seen: set[str] = set()
    relevant_positions: list[tuple[int, str]] = []
    for i, chunk_id in enumerate(ranked, start=1):
        if chunk_id in gold_ids and chunk_id not in seen:
            relevant_positions.append((i, chunk_id))
        seen.add(chunk_id)
    hits = len(relevant_positions)
    precision = hits / k if k else 0.0
    recall = hits / len(gold_ids)
    first_rank = relevant_positions[0][0] if relevant_positions else None
    mrr = 1.0 / first_rank if first_rank else 0.0

    def dcg(grades: list[int]) -> float:
        return sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))

    seen_for_dcg: set[str] = set()
    actual_grades = []
    for cid in ranked:
        actual_grades.append(gold_grades.get(cid, 0) if cid not in seen_for_dcg else 0)
        seen_for_dcg.add(cid)
    ideal_grades = sorted(gold_grades.values(), reverse=True)[:k]
    ideal_dcg = dcg(ideal_grades)
    ndcg = dcg(actual_grades) / ideal_dcg if ideal_dcg else 0.0

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "hit_at_k": 1.0 if hits else 0.0,
        "mrr_at_k": mrr,
        "ndcg_at_k": ndcg,
        "hits": hits,
        "gold_count": len(gold_ids),
        "retrieved_count": len(ranked),
    }


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _ratio_or_none(num: float, den: float) -> float | None:
    """None means not applicable: there was nothing to measure."""
    return num / den if den else None


def binary_metrics(expected: Iterable[bool | None], actual: Iterable[bool | None]) -> dict[str, float | int | None]:
    """Case-level outcome metrics, used for ticket creation and escalation.

    A pair with an unknown side (None), such as a failed collection, is excluded.
    A ratio with a zero denominator is None, never 0.0.
    """
    expected, actual = list(expected), list(actual)
    if len(expected) != len(actual):
        raise ValueError("expected and actual must have the same length.")
    if any(v is not None and type(v) is not bool for v in expected + actual):
        raise ValueError("expected and actual may only contain bool or None.")

    pairs = [(e, a) for e, a in zip(expected, actual) if e is not None and a is not None]
    tp = sum(e and a for e, a in pairs)
    fp = sum((not e) and a for e, a in pairs)
    fn = sum(e and (not a) for e, a in pairs)
    tn = sum((not e) and (not a) for e, a in pairs)
    return {"precision": _ratio_or_none(tp, tp + fp), "recall": _ratio_or_none(tp, tp + fn),
            "f1": _ratio_or_none(2 * tp, 2 * tp + fp + fn), "accuracy": _ratio_or_none(tp + tn, len(pairs)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "support": len(pairs)}


def ticket_reason_metrics(checks: Iterable[dict[str, Any]]) -> dict[str, float | int | None]:
    """Share of ticket-expected cases whose actual reason matched the expected one.

    Takes the per-case "ticket_reason" checks. A missing ticket counts as incorrect.
    Unobserved cases (pass is None) are excluded.
    """
    results = [c["pass"] for c in checks if c.get("pass") is not None]
    correct = sum(map(bool, results))
    return {"evaluated": len(results), "correct": correct, "accuracy": _ratio_or_none(correct, len(results))}


def classification_report(expected: list[Any], actual: list[Any]) -> dict[str, Any]:
    """Calculate classification metrics using pure Python.

    Missing predictions are treated as a separate incorrect class.
    """
    if len(expected) != len(actual):
        raise ValueError("expected and actual must have the same length.")

    valid = [
        (e, a if a is not None else "<MISSING>")
        for e, a in zip(expected, actual)
        if e is not None
    ]

    if not valid:
        return {
            "count": 0,
            "accuracy": None,
            "macro_f1": None,
            "per_class": {},
            "confusion_matrix": {},
        }

    y_true = [e for e, _ in valid]
    y_pred = [a for _, a in valid]

    labels = sorted(set(y_true) | set(y_pred))

    per_class = {}
    confusion_matrix = {}

    for label in labels:
        tp = sum(
            true == label and pred == label
            for true, pred in valid
        )
        fp = sum(
            true != label and pred == label
            for true, pred in valid
        )
        fn = sum(
            true == label and pred != label
            for true, pred in valid
        )

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)

        support = sum(true == label for true in y_true)

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

        confusion_matrix[label] = {
            predicted_label: sum(
                true == label and pred == predicted_label
                for true, pred in valid
            )
            for predicted_label in labels
        }

    accuracy = sum(
        true == pred for true, pred in valid
    ) / len(valid)

    macro_f1 = sum(
        metrics["f1"] for metrics in per_class.values()
    ) / len(per_class)

    return {
        "count": len(valid),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
    }

def mean_metric(case_metrics: list[dict[str, Any]], key: str) -> float | None:
    values = [float(x[key]) for x in case_metrics if x.get(key) is not None and math.isfinite(float(x[key]))]
    return sum(values) / len(values) if values else None


def latency_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean_seconds": None, "p50_seconds": None, "p95_seconds": None, "min_seconds": None, "max_seconds": None}
    xs = sorted(values)
    def percentile(p: float) -> float:
        if len(xs) == 1:
            return xs[0]
        rank = (len(xs) - 1) * p
        lo = math.floor(rank)
        hi = math.ceil(rank)
        if lo == hi:
            return xs[lo]
        return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)
    return {
        "count": len(xs),
        "mean_seconds": sum(xs) / len(xs),
        "p50_seconds": percentile(0.50),
        "p95_seconds": percentile(0.95),
        "min_seconds": xs[0],
        "max_seconds": xs[-1],
    }


def numeric_summary(values: list[float]) -> dict[str, float | int | None]:
    """Summarize a numeric distribution without labeling it as latency."""
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    xs = sorted(float(x) for x in values)
    def percentile(p: float) -> float:
        if len(xs) == 1:
            return xs[0]
        rank = (len(xs) - 1) * p
        lo, hi = math.floor(rank), math.ceil(rank)
        if lo == hi:
            return xs[lo]
        return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)
    return {
        "count": len(xs),
        "mean": sum(xs) / len(xs),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "min": xs[0],
        "max": xs[-1],
    }