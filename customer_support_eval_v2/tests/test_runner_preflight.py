from pathlib import Path

import pytest

from customer_support_eval.dataset import load_dataset
from customer_support_eval.runner import preflight, LiveRunConfigurationError

DATASET = Path(__file__).parents[1] / "datasets" / "customer_support_eval_dataset_v2.json"


class PreflightDB:
    def __init__(self, dataset, valid_order_customer="eval-customer", fake_order_exists=False):
        self.dataset = dataset
        self.valid_order_customer = valid_order_customer
        self.fake_order_exists = fake_order_exists

    def select(self, table, filters=None, columns="*", order=None, limit=None):
        filters = filters or {}
        if table == "customers":
            return [{"id": "eval-customer"}]
        if table == "faq_chunks":
            chunks = self.dataset["knowledge_base_snapshot"]["chunks"]
            if filters.get("id"):
                return [
                    {
                        "id": item["chunk_id"],
                        "article_id": item["article_id"],
                        "chunk_reference": item["chunk_reference"],
                        "chunk_index": item.get("chunk_index", 0),
                        "content": item["content"],
                    }
                    for item in chunks
                ]
            return [{"id": item["chunk_id"]} for item in chunks]
        if table == "orders":
            ref = filters.get("order_number", "")
            if ref == "eq.ZEN-10001":
                return [{"id": "order-1", "customer_id": self.valid_order_customer, "order_number": "ZEN-10001"}]
            if self.fake_order_exists:
                return [{"id": "fake-order", "customer_id": "someone", "order_number": ref.removeprefix("eq.")}]
            return []
        return []


def test_preflight_checks_shared_valid_order_and_fake_references():
    dataset = load_dataset(DATASET)
    result = preflight(PreflightDB(dataset), dataset, customer_id="eval-customer")
    assert result["benchmark_order_verified"] is True
    assert result["benchmark_order_customer_match"] is True
    assert result["fake_order_references_absent"] is True


def test_preflight_rejects_shared_order_owned_by_another_customer():
    dataset = load_dataset(DATASET)
    with pytest.raises(LiveRunConfigurationError, match="does not belong"):
        preflight(
            PreflightDB(dataset, valid_order_customer="different-customer"),
            dataset,
            customer_id="eval-customer",
        )
