from customer_support_eval.collector import collect_case_results
from customer_support_eval.scoring import score_case


class FakeDB:
    """Applies the eq./in. filters and ordering the collector asks for."""

    def __init__(self, **tables):
        self.tables = tables
        self.calls = {}

    def select(self, table, filters, columns="*", order=None, limit=None):
        assert table != "conversation_audit_logs", "audit logs must not be queried"
        self.calls[table] = {"filters": filters, "order": order}
        rows = [r for r in self.tables.get(table, []) if all(_match(r.get(k), v) for k, v in filters.items())]
        for part in reversed(order.split(",") if order else []):
            column, direction = part.split(".")
            rows.sort(key=lambda r: r[column], reverse=direction == "desc")
        return rows[:limit]


def _match(value, condition):
    if condition.startswith("eq."):
        return value == condition[3:]
    return value in condition[4:-1].split(",")


def ticket(ticket_id, conversation="c1", reason="Order not found", created="2026-12-26T10:00:00+00:00"):
    return {"id": ticket_id, "conversation_id": conversation, "reason": reason, "created_at": created}


def collect(db):
    return collect_case_results(db, "c1", "customer-msg")


def test_ticket_id_and_reason_reach_scoring():
    actual = collect(FakeDB(tickets=[ticket("t1")]))
    assert [(t["id"], t["reason"]) for t in actual["tickets"]] == [("t1", "Order not found")]
    case = {"test_id": "F21", "scenario": "order_not_found", "reason": "Order not found",
            "workflow_expected": {"ticket_expected": True}}
    assert score_case(case, actual)["workflow"]["ticket_reason"]["pass"] is True


def test_no_ticket_and_no_rows_is_a_valid_empty_result():
    actual = collect(FakeDB())
    assert actual["tickets"] == []
    assert actual["ai_response"] is None
    assert actual["retrieved_chunks"] == []


def test_only_this_conversations_tickets_are_collected():
    db = FakeDB(tickets=[ticket("other", conversation="c2"), ticket("mine")])
    assert [t["id"] for t in collect(db)["tickets"]] == ["mine"]
    assert db.calls["tickets"]["filters"] == {"conversation_id": "eq.c1"}


def test_multiple_tickets_are_all_kept_in_a_stable_order():
    rows = [
        ticket("b"),
        ticket("a"),
        ticket("z", created="2026-12-26T09:00:00+00:00"),
    ]
    for ordering in (rows, rows[::-1]):
        db = FakeDB(tickets=list(ordering))
        assert [t["id"] for t in collect(db)["tickets"]] == ["z", "a", "b"]
        assert db.calls["tickets"]["order"] == "created_at.asc,id.asc"


def test_ai_response_is_found_without_message_id_filter():
    def version(content, author, created, conversation="c1"):
        return {"conversation_id": conversation, "author_type": author, "content": content,
                "created_at": created, "message_id": "ai-msg"}

    db = FakeDB(message_versions=[
        version("old", "ai", "2026-12-26T10:00:00"),
        version("latest", "ai", "2026-12-26T10:01:00"),
        version("human edit", "agent", "2026-12-26T10:02:00"),
        version("other case", "ai", "2026-12-26T10:03:00", conversation="c2"),
    ])
    assert collect(db)["ai_response"] == "latest"
    assert "message_id" not in db.calls["message_versions"]["filters"]


def test_retrieval_sources_are_joined_in_rank_order():
    db = FakeDB(
        ai_response_sources=[
            {"message_id": "customer-msg", "chunk_id": "k2", "rank": 2, "similarity_score": 0.7},
            {"message_id": "customer-msg", "chunk_id": "k1", "rank": 1, "similarity_score": 0.9},
        ],
        faq_chunks=[{"id": "k1", "chunk_reference": "A1"}, {"id": "k2", "chunk_reference": "A2"}],
    )
    assert [c["chunk_reference"] for c in collect(db)["retrieved_chunks"]] == ["A1", "A2"]


def test_workflow_audit_data_is_not_collected():
    assert "audit_events" not in collect(FakeDB())