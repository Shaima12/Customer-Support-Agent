
import csv

from customer_support_eval.runner import _write_case_csv

def test_csv_export_includes_generation_metrics(tmp_path):
    scores = [
        {
            "test_id": "N01",
            "scenario": "normal_answerable",
            "rag_complexity": "single_evidence",
            "actual": {
                "retrieved_chunk_references": ["A1"],
                "ticket_reasons": [],
            },
            "classification": {},
            "retrieval": {},
            "workflow": {},
            "generation": {
                "faithfulness": {"score": 1.0, "success": True},
                "answer_relevancy": {"score": 0.95, "success": True},
                "contextual_precision": {"score": 0.90, "success": True},
                "contextual_recall": {"score": 0.85, "success": True},
            },
        }
    ]

    raw = [
        {
            "test_id": "N01",
            "completed": True,
            "latency_seconds": 2.5,
            "conversation_id": "test-conversation",
            "message_id": "test-message",
        }
    ]

    output_file = tmp_path / "test_report.csv"

    _write_case_csv(output_file, scores, raw)

    with output_file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1

    row = rows[0]

    assert float(row["faithfulness_score"]) == 1.0
    assert float(row["answer_relevancy_score"]) == 0.95
    assert float(row["contextual_precision_score"]) == 0.90
    assert float(row["contextual_recall_score"]) == 0.85

    assert row["faithfulness_success"] == "True"
    assert row["answer_relevancy_success"] == "True"
    assert row["contextual_precision_success"] == "True"
    assert row["contextual_recall_success"] == "True"