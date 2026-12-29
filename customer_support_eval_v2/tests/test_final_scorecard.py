from pathlib import Path

from customer_support_eval.dataset import load_dataset
from customer_support_eval.scoring import score_case, aggregate_report

DATASET = Path(__file__).parents[1] / "datasets" / "customer_support_eval_dataset_v2.json"


def _actual_for_case(case):
    expected = case["classification_expected"]
    scenario = case["scenario"]
    tickets = []
    if scenario == "angry_customer_escalation":
        tickets = [{"id": f"ticket-{case['test_id']}", "reason": "Customer is angry (urgency score: 75)"}]
    elif scenario == "out_of_scope_low_rag_confidence":
        tickets = [{"id": f"ticket-{case['test_id']}", "reason": "Low RAG confidence (71%). The available knowledge base sources do not sufficiently answer the customer's question. Human expertise is required."}]
    elif scenario == "order_not_found":
        tickets = [{"id": f"ticket-{case['test_id']}", "reason": "Order not found"}]

    chunks = []
    for rank, gold in enumerate(case["retrieval_expected"]["gold_relevant_chunks"], start=1):
        snapshot = next(
            item for item in _DATA["knowledge_base_snapshot"]["chunks"]
            if item["chunk_id"] == gold["chunk_id"]
        )
        chunks.append({
            "chunk_id": gold["chunk_id"],
            "chunk_reference": gold["chunk_reference"],
            "content": snapshot["content"],
            "rank": rank,
            "similarity_score": 0.9,
        })

    return {
        "classification_actual": expected.copy(),
        "retrieved_chunks": chunks,
        "tickets": tickets,
        "ai_response": "Expected synthetic answer" if scenario in {"normal_answerable", "out_of_scope_low_rag_confidence"} else None,
        "conversation_status": "new",
    }


_DATA = load_dataset(DATASET)


def test_final_resume_scorecard_uses_agreed_populations_and_metrics():
    cases = _DATA["cases"]
    scores = [score_case(case, _actual_for_case(case)) for case in cases]
    raw = [
        {"test_id": case["test_id"], "status": "completed", "completed": True, "latency_seconds": 14.0}
        for case in cases
    ]
    scenario_counts = {
        scenario: sum(case["scenario"] == scenario for case in cases)
        for scenario in sorted({case["scenario"] for case in cases})
    }
    summary = aggregate_report(scores, raw, {"selected_scenario_counts": scenario_counts})

    assert summary["classification"]["overall_macro_f1"]["score"] == 1.0
    assert summary["classification"]["overall_macro_f1"]["evaluated_fields"] == 4
    assert summary["classification"]["order_reference_exact_match"]["count"] == 60
    assert summary["classification"]["order_reference_exact_match"]["accuracy"] == 1.0

    assert summary["retrieval"]["evaluated_cases"] == 30
    assert summary["retrieval"]["recall_at_k"] == 1.0
    assert summary["retrieval"]["by_complexity"]["single_evidence"]["evaluated_cases"] == 10
    assert summary["retrieval"]["by_complexity"]["two_evidence"]["evaluated_cases"] == 10
    assert summary["retrieval"]["by_complexity"]["three_evidence"]["evaluated_cases"] == 10

    assert summary["failure_handling"]["selected_failure_cases"] == 30
    assert summary["failure_handling"]["evaluated_cases"] == 30
    assert summary["failure_handling"]["passed_cases"] == 30
    assert summary["failure_handling"]["success_rate"] == 1.0
    assert summary["failure_handling"]["complete_coverage"] is True

    assert summary["ticket_metrics"]["creation"]["f1"] == 1.0
    assert summary["ticket_metrics"]["count_accuracy"] == 1.0
    assert summary["ticket_metrics"]["reason_accuracy"] == 1.0
    assert summary["latency"]["count"] == 60

    for metric in (
        "faithfulness", "answer_correctness", "answer_completeness",
        "answer_relevancy", "contextual_precision", "contextual_recall",
    ):
        assert summary["generation"][metric]["evaluated_cases"] == 0
