import json
from pathlib import Path

import pytest

from customer_support_eval.dataset import (
    DatasetValidationError,
    dataset_summary,
    load_dataset,
    validate_dataset,
)

DATASET = Path(__file__).parents[1] / "datasets" / "customer_support_eval_dataset_v2.json"
REASON_BY_SCENARIO = {
    "angry_customer_escalation": "Customer is angry",
    "out_of_scope_low_rag_confidence": "Low RAG confidence",
    "order_not_found": "Order not found",
}


def read_dataset():
    return json.loads(DATASET.read_text(encoding="utf-8"))


def test_dataset_has_60_cases_and_requested_distribution():
    data = load_dataset(DATASET)
    summary = dataset_summary(data)
    assert summary["total_cases"] == 60
    assert summary["scenarios"] == {
        "angry_customer_escalation": 10,
        "normal_answerable": 30,
        "order_not_found": 10,
        "out_of_scope_low_rag_confidence": 10,
    }
    assert summary["rag_complexity"] == {
        "single_evidence": 10,
        "two_evidence": 10,
        "three_evidence": 10,
    }


def test_every_case_has_reason_and_failure_cases_expect_exactly_one_ticket():
    data = load_dataset(DATASET)
    for case in data["cases"]:
        assert "reason" in case
        if case["scenario"] == "normal_answerable":
            assert case["reason"] is None
            assert case["workflow_expected"]["ticket_expected"] is False
        else:
            assert case["reason"] == REASON_BY_SCENARIO[case["scenario"]]
            assert case["workflow_expected"]["ticket_expected"] is True
            assert case["workflow_expected"]["ticket_count_expected"] == 1


def test_all_non_order_failure_messages_contain_shared_order_reference():
    data = load_dataset(DATASET)
    for case in data["cases"]:
        if case["scenario"] != "order_not_found":
            assert "ZEN-10001" in case["message"]
            assert case["classification_expected"]["order_reference"] == "ZEN-10001"


def test_order_not_found_has_five_missing_and_five_fake_references():
    data = load_dataset(DATASET)
    cases = [case for case in data["cases"] if case["scenario"] == "order_not_found"]
    missing = [case for case in cases if case["classification_expected"]["order_reference"] is None]
    fake = [case for case in cases if case["classification_expected"]["order_reference"] is not None]
    assert len(missing) == 5
    assert len(fake) == 5
    assert all("ZEN-10001" not in case["message"] for case in missing)
    assert all(case["classification_expected"]["order_reference"] in case["message"] for case in fake)


def test_every_gold_chunk_matches_snapshot_and_expected_complexity():
    data = load_dataset(DATASET)
    chunks = {item["chunk_id"]: item for item in data["knowledge_base_snapshot"]["chunks"]}
    assert len(chunks) == 10
    for case in data["cases"]:
        gold = case["retrieval_expected"]["gold_relevant_chunks"]
        if case["scenario"] == "normal_answerable":
            expected_count = {
                "single_evidence": 1,
                "two_evidence": 2,
                "three_evidence": 3,
            }[case["rag_complexity"]]
            assert len(gold) == expected_count
            for item in gold:
                snapshot_item = chunks[item["chunk_id"]]
                assert snapshot_item["chunk_reference"] == item["chunk_reference"]
                assert snapshot_item["article_id"] == item["article_id"]
        else:
            assert gold == []


def test_all_normal_cases_have_reference_answers():
    data = load_dataset(DATASET)
    normal = [case for case in data["cases"] if case["scenario"] == "normal_answerable"]
    assert len(normal) == 30
    assert all(case["generation_expected"]["reference_answer"].strip() for case in normal)
    assert all(case["generation_expected"]["gold_source_answers"] for case in normal)


def test_missing_reason_field_is_rejected():
    data = read_dataset()
    del data["cases"][0]["reason"]
    with pytest.raises(DatasetValidationError, match="missing required 'reason'"):
        validate_dataset(data)
