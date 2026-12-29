from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from .supabase_rest import SupabaseRest


def _parse_timestamp(value: Any) -> datetime | None:
    """Parse a Supabase timestamp; return None if it is missing or invalid."""
    if not isinstance(value, str) or not value:
        return None
    text = value.replace("Z", "+00:00")
    # Python 3.10 only accepts 3 or 6 fractional digits.
    text = re.sub(
        r"\.(\d+)", lambda m: "." + m.group(1)[:6].ljust(6, "0"), text
    )
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _select_ai_version(
    versions: list[dict[str, Any]],
    customer_created_at: Any,
) -> dict[str, Any] | None:
    """Pick the latest AI version created after the customer message.

    `versions` must be ordered newest first. If the customer message has no
    usable timestamp, the newest version in the conversation is returned.
    """
    asked_at = _parse_timestamp(customer_created_at)
    if asked_at is None:
        return versions[0] if versions else None

    later = []
    for version in versions:
        created_at = _parse_timestamp(version.get("created_at"))
        if created_at is not None and created_at > asked_at:
            later.append((created_at, str(version.get("id") or ""), version))

    return max(later, key=lambda item: item[:2])[2] if later else None


def collect_case_results(
    db: SupabaseRest,
    conversation_id: str,
    message_id: str,
) -> dict[str, Any]:
    conversations = db.select(
        "conversations", {"id": f"eq.{conversation_id}"}, columns="*"
    )
    conversation = conversations[0] if conversations else {}

    messages = db.select(
        "messages", {"id": f"eq.{message_id}"}, columns="*"
    )
    customer_message = messages[0] if messages else {}

    # AI versions have a NULL message_id, so match them by conversation only.
    versions = db.select(
        "message_versions",
        {
            "conversation_id": f"eq.{conversation_id}",
            "author_type": "eq.ai",
        },
        columns="*",
        order="created_at.desc,id.desc",
        limit=10,
    )

    sources = db.select(
        "ai_response_sources",
        {"message_id": f"eq.{message_id}"},
        columns="id,message_id,chunk_id,similarity_score,rank,created_at",
        order="rank.asc",
    )
    chunk_ids = list(dict.fromkeys(
        source["chunk_id"] for source in sources if source.get("chunk_id")
    ))
    chunk_map: dict[str, dict[str, Any]] = {}
    if chunk_ids:
        chunks = db.select(
            "faq_chunks",
            {"id": "in.(" + ",".join(chunk_ids) + ")"},
            columns="id,article_id,chunk_reference,chunk_index,content",
        )
        chunk_map = {chunk["id"]: chunk for chunk in chunks}

    retrieved = []
    for source in sources:
        chunk = chunk_map.get(source.get("chunk_id"), {})
        retrieved.append({
            "chunk_id": source.get("chunk_id"),
            "article_id": chunk.get("article_id"),
            "chunk_reference": chunk.get("chunk_reference"),
            "content": chunk.get("content"),
            "rank": source.get("rank"),
            "similarity_score": source.get("similarity_score"),
        })
    retrieved.sort(key=lambda item: (item["rank"] is None, item["rank"] or 10**9))

    tickets = db.select(
        "tickets",
        {"conversation_id": f"eq.{conversation_id}"},
        columns="*",
        order="created_at.asc,id.asc",
    )

    # Audit events are useful diagnostics but are not required to score the
    # agreed classification/RAG/generation/ticket metrics. Keep collection
    # non-blocking when the audit table is unavailable in a test environment.
    try:
        audit_events = db.select(
            "conversation_audit_logs",
            {"conversation_id": f"eq.{conversation_id}"},
            columns="*",
            order="created_at.asc,id.asc",
        )
    except Exception:
        audit_events = []

    audit_events = [
        event for event in audit_events
        if not isinstance(event.get("metadata"), dict)
        or not event["metadata"].get("message_id")
        or event["metadata"].get("message_id") == message_id
    ]

    latest_version = _select_ai_version(
        versions, customer_message.get("created_at")
    )
    return {
        "conversation": conversation,
        "customer_message": customer_message,
        "ai_response": latest_version.get("content") if latest_version else None,
        "ai_response_version": latest_version,
        "retrieved_chunks": retrieved,
        "tickets": tickets,
        "audit_events": audit_events,
        "classification_actual": {
            "language": conversation.get("language"),
            "intent": conversation.get("intent"),
            "queue": conversation.get("queue"),
            "sentiment": conversation.get("sentiment"),
            "order_reference": conversation.get("order_number"),
        },
        "conversation_status": conversation.get("status"),
    }