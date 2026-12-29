import json
from pathlib import Path

import pytest

from customer_support_eval.dataset import DatasetValidationError, validate_dataset

DATASET = Path(__file__).parents[1] / "datasets" / "customer_support_eval_dataset_v2.json"


def read_dataset():
    return json.loads(DATASET.read_text(encoding="utf-8"))


def _case(data, test_id):
    return next(item for item in data["cases"] if item["test_id"] == test_id)


def test_null_reason_is_valid_for_cases_without_ticket():
    data = read_dataset()
    _case(data, "N01")["reason"] = None
    validate_dataset(data)


def test_missing_reason_key_is_rejected_for_every_case():
    data = read_dataset()
    del _case(data, "N01")["reason"]
    with pytest.raises(DatasetValidationError, match="missing required 'reason'"):
        validate_dataset(data)


def test_ticket_scenarios_require_their_canonical_reason():
    data = read_dataset()
    _case(data, "F11")["reason"] = None
    with pytest.raises(DatasetValidationError, match="expected reason"):
        validate_dataset(data)
