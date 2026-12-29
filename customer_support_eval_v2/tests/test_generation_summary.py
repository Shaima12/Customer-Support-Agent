import pytest

from customer_support_eval.scoring import (
    GENERATION_METRICS,
    _generation_metric_summary,
    aggregate_report,
)

COMPLETED = {"status": "completed", "score": 0.8}


def _case(record, scenario="normal_answerable"):
    generation = None if record is None else {name: record for name in GENERATION_METRICS}
    return {"scenario": scenario, "generation": generation}


@pytest.mark.parametrize(
    "tenth, failed, deferred, pending",
    [
        (COMPLETED, 0, 0, 0),
        # A stray score on a non-completed record must still be ignored.
        ({"status": "error", "score": 0.0}, 1, 0, 0),
        ({"status": "deferred", "score": 0.0}, 0, 1, 0),
        (None, 0, 0, 1),
    ],
    ids=["all_completed", "one_error", "one_deferred", "one_missing"],
)
def test_coverage_of_ten_cases(tenth, failed, deferred, pending):
    summary = _generation_metric_summary([_case(COMPLETED) for _ in range(9)] + [_case(tenth)])
    evaluated = 10 - failed - deferred - pending

    assert set(summary) == set(GENERATION_METRICS)
    for metric in summary.values():
        assert metric == {
            "mean_score": pytest.approx(0.8),
            "expected_cases": 10,
            "evaluated_cases": evaluated,
            "failed_cases": failed,
            "deferred_cases": deferred,
            "pending_cases": pending,
            "coverage_rate": pytest.approx(evaluated / 10),
            "complete": evaluated == 10,
        }


def test_legacy_record_counts_and_completed_without_score_is_pending():
    cases = [_case({"score": 0.5}), _case({"status": "completed", "score": None})]
    metric = _generation_metric_summary(cases)["faithfulness"]
    assert (metric["evaluated_cases"], metric["pending_cases"], metric["mean_score"]) == (1, 1, 0.5)
    assert metric["complete"] is False


def test_other_scenarios_are_not_counted():
    metric = _generation_metric_summary([_case(COMPLETED, "order_not_found")])["faithfulness"]
    assert (metric["expected_cases"], metric["evaluated_cases"], metric["mean_score"]) == (0, 0, None)
    assert metric["coverage_rate"] is None
    assert metric["complete"] is False


def _report_metric(supplied, metadata):
    cases = [_case(COMPLETED) for _ in range(supplied)]
    return aggregate_report(cases, [], metadata)["generation"]["faithfulness"]


def _selected(count):
    return {"selected_scenario_counts": {"normal_answerable": count}}


def test_case_missing_from_results_stays_in_the_denominator():
    assert _report_metric(9, _selected(10)) == {
        "mean_score": pytest.approx(0.8),
        "expected_cases": 10,
        "evaluated_cases": 9,
        "failed_cases": 0,
        "deferred_cases": 0,
        "pending_cases": 1,
        "coverage_rate": pytest.approx(0.9),
        "complete": False,
    }


@pytest.mark.parametrize("metadata", [{}, {"selected_scenario_counts": {}}], ids=["no_counts", "no_key"])
def test_falls_back_to_supplied_results_without_a_metadata_count(metadata):
    metric = _report_metric(9, metadata)
    assert (metric["expected_cases"], metric["pending_cases"], metric["complete"]) == (9, 0, True)


def test_stale_metadata_count_cannot_give_negative_pending():
    metric = _report_metric(9, _selected(8))
    assert (metric["expected_cases"], metric["pending_cases"], metric["coverage_rate"]) == (9, 0, 1.0)
