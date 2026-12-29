from pathlib import Path

import customer_support_eval.runner as runner
from customer_support_eval.scoring import ticket_reason_matches


def test_angry_reason_accepts_current_and_legacy_dynamic_formats():
    assert ticket_reason_matches("Customer is angry", "Customer is angry")
    assert ticket_reason_matches("Customer is angry", "Customer is angry (urgency score: 92)")
    assert ticket_reason_matches("Customer is angry", "Customer is angry (92%)")
    assert ticket_reason_matches("Customer is angry", "Customer is angry (92.5%)")
    assert ticket_reason_matches("Customer is angry", "  CUSTOMER IS ANGRY (92%)  ")


def test_dataset_hash_falls_back_to_canonical_object_for_test_doubles():
    fake_dataset = {"dataset_version": "test", "cases": [{"test_id": "N01"}]}
    first = runner._dataset_sha256("file-that-does-not-exist.json", fake_dataset)
    second = runner._dataset_sha256("file-that-does-not-exist.json", fake_dataset)
    assert len(first) == 64
    assert first == second
