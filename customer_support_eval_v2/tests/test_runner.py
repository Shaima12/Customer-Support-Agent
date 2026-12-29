import csv
import json
from types import SimpleNamespace

import pytest

from customer_support_eval import runner


def make_case(test_id, scenario="order_not_found", reason="Order not found", ticket=True, order_ref=None):
    return {
        "test_id": test_id, "scenario": scenario, "message": test_id, "reason": reason,
        "classification_expected": {"order_reference": order_ref},
        "workflow_expected": {"ticket_expected": ticket, "ticket_count_expected": int(ticket),
                              "escalation_expected": None if ticket else False},
    }


def snapshot(tickets=(), reply=None, classified=True):
    value = "x" if classified else None
    return {
        "classification_actual": {k: value for k in runner.CLASSIFICATION_FIELDS},
        "tickets": [{"id": str(i), "reason": r} for i, r in enumerate(tickets)],
        "ai_response": reply, "retrieved_chunks": [], "conversation_status": "open",
    }


class FakeDB:
    def __init__(self, *a):
        self.messages = []
        self.message_rows = []

    def insert(self, table, row):
        if table == "conversations":
            return {"id": "conv"}
        record = {
            "id": row["content"],
            "conversation_id": row["conversation_id"],
            "external_message_id": row["external_message_id"],
            "sender_type": row["sender_type"],
            "content": row["content"],
        }
        self.message_rows.append(record)
        self.messages.append(row["content"])
        return dict(record)

    def select(self, table, filters=None, columns="*", limit=None):
        assert table == "messages", f"FakeDB cannot select from {table}"
        rows = self.message_rows
        for field, condition in (filters or {}).items():
            operator, _, value = condition.partition(".")
            assert operator == "eq", f"FakeDB cannot filter with {operator}"
            rows = [row for row in rows if str(row.get(field)) == value]
        if limit is not None:
            rows = rows[:limit]
        if columns == "*":
            return [dict(row) for row in rows]
        names = columns.split(",")
        return [{name: row.get(name) for name in names} for row in rows]

    def close(self):
        pass


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run run_live with fake I/O. behaviour maps test_id -> snapshot, exception or list of both."""
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(runner, "time", SimpleNamespace(
        monotonic=lambda: clock[0], perf_counter=lambda: clock[0], sleep=sleep))
    db = FakeDB()
    monkeypatch.setattr(runner, "SupabaseRest", lambda *a: db)
    monkeypatch.setattr(runner, "LangfuseReporter", lambda: SimpleNamespace(
        record_case=lambda *a: None, flush=lambda: None))
    monkeypatch.setattr(runner, "check_live_config", lambda: dict.fromkeys(
        ("supabase_url", "service_role_key", "customer_id", "channel"), "x"))
    monkeypatch.setattr(runner, "preflight", lambda *a, **k: {})
    monkeypatch.setenv("EVAL_POLL_TIMEOUT_SECONDS", "10")

    def _run(cases, behaviour):
        def collect(_db, _conversation_id, message_id):
            item = behaviour[message_id]
            if isinstance(item, list):
                item = item.pop(0) if len(item) > 1 else item[0]
            if isinstance(item, Exception):
                raise item
            return item

        monkeypatch.setattr(runner, "collect_case_results", collect)
        monkeypatch.setattr(runner, "load_dataset", lambda _: {"cases": cases})
        summary = runner.run_live("unused.json", tmp_path)
        full = json.loads(next(tmp_path.glob("run_*.json")).read_text(encoding="utf-8"))
        with (tmp_path / "latest_case_results.csv").open(encoding="utf-8-sig") as f:
            rows = {r["test_id"]: r for r in csv.DictReader(f)}
        return summary, {s["test_id"]: s for s in full["case_scores"]}, rows, db

    return _run


def test_ticket_expectations_and_actuals_reach_scoring_and_reports(run):
    summary, scores, rows, _ = run([make_case("F21")], {"F21": snapshot(["Order not found"])})
    checks = scores["F21"]["workflow"]
    assert checks["ticket_expected"]["pass"] is True
    assert checks["ticket_reason"]["actual"] == ["Order not found"]
    assert checks["ticket_reason"]["pass"] is True
    assert summary["ticket_reason_metrics"] == {"evaluated": 1, "correct": 1, "accuracy": 1.0}
    assert rows["F21"]["ticket_reason_pass"] == "True"


def test_missing_ticket_is_a_failure_not_an_error(run):
    summary, scores, rows, _ = run([make_case("F21")], {"F21": snapshot()})
    assert scores["F21"]["execution_status"] == "timeout"
    assert scores["F21"]["ticket_exists"] is False
    assert scores["F21"]["workflow"]["ticket_expected"]["pass"] is False
    assert scores["F21"]["workflow"]["ticket_reason"]["pass"] is False
    assert summary["errored_cases"] == 0


def test_collection_failure_is_not_a_no_ticket_pass_and_is_isolated(run):
    cases = [make_case("N01", "normal_answerable", None, False), make_case("F21")]
    summary, scores, rows, _ = run(
        cases, {"N01": RuntimeError("db down"), "F21": snapshot(["Order not found"])})
    assert scores["N01"]["execution_status"] == "error"
    assert scores["N01"]["ticket_exists"] is None
    assert scores["N01"]["workflow"] == {}
    assert rows["N01"]["ticket_expected_pass"] == ""
    assert "db down" in rows["N01"]["error"]
    assert summary["errored_test_ids"] == ["N01"]
    assert scores["F21"]["workflow"]["ticket_expected"]["pass"] is True


def test_transient_read_error_is_retried_without_resubmitting(run):
    reads = [RuntimeError("blip"), snapshot(["Order not found"])]
    _, scores, _, db = run([make_case("F21")], {"F21": reads})
    assert scores["F21"]["execution_status"] == "completed"
    assert db.messages == ["F21"]


def test_timeout_cannot_prove_that_nothing_happened(run):
    cases = [make_case("N01", "normal_answerable", None, False)]
    _, scores, _, _ = run(cases, {"N01": snapshot(classified=False)})
    assert scores["N01"]["execution_status"] == "timeout"
    for name in ("ticket_expected", "ticket_count", "escalation"):
        assert scores["N01"]["workflow"][name]["pass"] is None
    assert "order_reference" not in scores["N01"]["classification"]


def test_waits_for_ai_reply_using_the_scenario():
    normal = make_case("N01", "normal_answerable", None, False)
    assert not runner._is_ready(normal, snapshot())
    assert runner._is_ready(normal, snapshot(reply="answer"))
    angry = make_case("F01", "angry_customer_escalation", "Customer is angry")
    angry["workflow_expected"]["escalation_expected"] = None
    assert runner._is_ready(angry, snapshot(["Customer is angry"]))


def test_no_workflow_evidence_is_required_or_reported(run, monkeypatch):
    monkeypatch.setenv("EVAL_REQUIRE_AUDIT_COMPLETION", "true")
    summary, scores, _, _ = run([make_case("F21")], {"F21": snapshot(["Order not found"])})
    assert scores["F21"]["execution_status"] == "completed"
    assert "workflow_durations" not in summary
    assert not {"audit_workflows", "audit_event_count"} & set(scores["F21"]["actual"])


def test_null_ticket_reason_does_not_crash_the_csv(run):
    _, _, rows, _ = run([make_case("F21")], {"F21": snapshot([None])})
    assert rows["F21"]["ticket_reason_pass"] == "False"