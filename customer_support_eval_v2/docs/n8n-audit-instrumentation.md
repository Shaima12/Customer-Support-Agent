# n8n workflow audit events for evaluation

The evaluation runner reads `conversation_audit_logs` to verify workflow sequence. It does not infer W1/W2/W3 from `conversations.status` because final state cannot prove the exact execution path.

## Required event contract

Insert one audit row when each workflow starts and completes. At minimum, completion events must be emitted for W1, W2, and W3. Keep the same `conversation_id` and `message_id` throughout the workflow chain.

Example `conversation_audit_logs` row:

```json
{
  "conversation_id": "<conversation UUID>",
  "actor_type": "system",
  "action": "workflow_completed",
  "metadata": {
    "message_id": "<customer message UUID>",
    "workflow": "W2",
    "execution_id": "<n8n execution id>",
    "route": "normal_answer",
    "rag_confidence": 0.42,
    "confidence_threshold": 0.50,
    "confidence_decision": "escalate",
    "parent_execution_id": "<W1 execution id>"
  }
}
```

Use the exact `metadata.workflow` values `W1`, `W2`, and `W3`. The collector reads rows ordered by `created_at`, extracts this value, and removes repeated consecutive workflow names. The scoring logic compares the ordered unique workflow list with the expected path:

| Scenario | Expected chain |
|---|---|
| Normal answerable | `W1 -> W2` |
| Angry customer | `W1 -> W3` |
| Insufficient RAG confidence | Candidate `W1 -> W2 -> W3`; W3 is conditional until threshold calibration |
| Order not found | `W1` (direct ticket branch) |

## Suggested n8n insertion points

1. **W1 start:** after receiving the message-created webhook and validating required IDs.
2. **W1 completion:** after classification and route selection; store the selected branch in `metadata.route`.
3. **W2 completion:** after the final W2 decision (including the low-confidence branch decision), not immediately after saving an answer if W2 still has downstream work.
4. **W2 confidence decision:** persist the confidence value calculated from the actual `search_faq_chunks` result rows, the configured threshold, and the resulting route in the W2 completion event. Do not use similarity values re-stated by the generation LLM as retrieval telemetry.
5. **W3 completion:** after ticket creation and conversation escalation updates succeed.
6. **Order-not-found direct branch:** after the W1 branch has created the ticket; emit a W1 completion event with `route: "order_not_found_direct_ticket"`.

For the Supabase Insert Row node, map:

- `conversation_id`: the input conversation UUID.
- `actor_type`: `system`.
- `action`: `workflow_started` or `workflow_completed`.
- `metadata`: JSON object containing `message_id`, `workflow`, `execution_id`, `route`, and optional `parent_execution_id`. W2 completion events should additionally contain `rag_confidence`, `confidence_threshold`, and `confidence_decision` once that calculation is verified.

Do not put customer email, phone, full message content, credentials, or other PII in audit metadata. The runner already has the message text in its synthetic dataset and correlates results by IDs.

## Why completion events matter

The workflow can be asynchronous. An AI answer might be saved before the low-confidence branch creates a ticket. A short polling grace period is not proof that all downstream work is complete. Completion events let the runner distinguish a fully completed chain from a partially persisted state. Until these events are added, workflow-chain score is reported as `unknown` when no audit evidence exists.
