from pathlib import Path

from customer_support_eval.dataset import load_dataset
from customer_support_eval.runner import _is_ready

DATASET = Path(__file__).parents[1] / "datasets" / "customer_support_eval_dataset_v2.json"


def _base_collected(**overrides):
    value = {
        "classification_actual": {
            "language": "fr",
            "intent": "other",
            "queue": "general",
            "sentiment": "neutral",
            "order_reference": "ZEN-10001",
        },
        "ai_response": "Réponse de test.",
        "tickets": [],
        "conversation_status": "new",
    }
    value.update(overrides)
    return value


def test_out_of_scope_case_waits_for_its_expected_ticket_and_reason():
    data = load_dataset(DATASET)
    case = next(item for item in data["cases"] if item["test_id"] == "F11")
    collected = _base_collected()
    assert _is_ready(case, collected) is False
    collected["tickets"] = [{"id": "ticket-1", "reason": "Low RAG confidence (71%). The available knowledge base sources do not sufficiently answer the customer's question. Human expertise is required."}]
    assert _is_ready(case, collected) is True


def test_angry_case_waits_for_ticket():
    data = load_dataset(DATASET)
    case = next(item for item in data["cases"] if item["test_id"] == "F01")
    collected = _base_collected(classification_actual={
        "language": "fr", "intent": "other", "queue": "general",
        "sentiment": "angry", "order_reference": "ZEN-10001",
    })
    assert _is_ready(case, collected) is False
    collected["tickets"] = [{"id": "ticket-1", "reason": "Customer is angry (urgency score: 75)"}]
    assert _is_ready(case, collected) is True


def test_order_not_found_missing_reference_must_not_extract_one():
    data = load_dataset(DATASET)
    case = next(item for item in data["cases"] if item["test_id"] == "F21")
    collected = _base_collected(
        classification_actual={
            "language": "fr", "intent": "tracking_problem", "queue": "delivery",
            "sentiment": "neutral", "order_reference": "ZEN-10001",
        },
        ai_response=None,
        tickets=[{"id": "ticket-1", "reason": "Order not found"}],
    )
    assert _is_ready(case, collected) is False
    collected["classification_actual"]["order_reference"] = None
    assert _is_ready(case, collected) is True


def test_order_not_found_fake_reference_must_match_exactly():
    data = load_dataset(DATASET)
    case = next(item for item in data["cases"] if item["test_id"] == "F26")
    collected = _base_collected(
        classification_actual={
            "language": "fr", "intent": "tracking_problem", "queue": "delivery",
            "sentiment": "neutral", "order_reference": "999997",
        },
        ai_response=None,
        tickets=[{"id": "ticket-1", "reason": "Order not found"}],
    )
    assert _is_ready(case, collected) is False
    collected["classification_actual"]["order_reference"] = "999996"
    assert _is_ready(case, collected) is True
