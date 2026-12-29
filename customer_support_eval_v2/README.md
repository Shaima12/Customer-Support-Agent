# Omnichannel Customer Support Evaluation Harness v2.1

A controlled, sequential evaluation harness for the n8n + Supabase customer-support application.

## What is included

- 60-case dataset v2.1.0 with exact IDs and FAQ answer text from the uploaded `faq_chunks` snapshot.
- RAG ground truth: 10 one-chunk, 10 two-chunk, and 10 three-chunk answerable cases.
- 30 workflow/failure cases: angry escalation, out-of-scope confidence handling, and order-not-found.
- Deterministic metrics: classification, order-reference exact match, Precision@3, Recall@3, Hit@3, MRR@3, nDCG@3, ticket/escalation outcomes, and latency percentiles.
- Live runner that creates one conversation + one customer message per case. The message INSERT fires your existing Supabase trigger, which invokes W1. The runner never calls the W1 webhook directly.
- Supabase collectors for `conversations`, `messages`, `message_versions`, `ai_response_sources`, `faq_chunks`, `tickets`, and `conversation_audit_logs`.
- Optional Langfuse v5 trace for each evaluation case.
- Optional DeepEval faithfulness, answer relevancy, contextual precision, and contextual recall.
- Exact expected workflow paths and an audit-event contract for W1/W2/W3.
- Optional per-workflow duration calculations from paired start/completion audit events.

## Important dataset semantics

The dataset is based on the user's Supabase export from 2026-12-17. It contains 10 chunks, each with one stored FAQ. The actual `faq_chunks.id` is the canonical identifier. `chunk_reference` values (`A1` ... `A10`) are readable labels only.

Every multi-evidence test is one customer message with multiple sub-questions/conditions. Its gold set contains the 2 or 3 exact chunk IDs manually judged necessary to answer all requested parts. Review these annotations before treating benchmark scores as final. The current KB has only 10 chunks, so this is a controlled functional benchmark, not evidence of large-corpus retrieval performance. The live preflight requires the FAQ corpus to match this exact snapshot; adding/removing chunks requires re-reviewing and versioning the golden set.

The out-of-scope cases have an empty gold set. They are descriptive calibration cases: W1/W2 should execute, while W3/ticket expectations remain unscored until the live confidence calculation and threshold are validated. The order-not-found IDs must be confirmed absent in the target test database before execution.

## Architecture

```text
pytest / Python runner
  -> create test conversation in Supabase
  -> insert one customer message in Supabase
  -> existing database trigger calls W1
  -> n8n W1 -> W2/W3 / direct W1 ticket branch
  -> poll persisted Supabase outputs
  -> calculate deterministic metrics
  -> optional DeepEval generation judge
  -> optional Langfuse evaluation trace
  -> JSON + CSV report
```

Supabase is the source of truth for application outputs. `message_id` is the primary correlation key; `conversation_id` is the isolation key. Workflow chain order is only reported when W1/W2/W3 write audit events into `conversation_audit_logs`. Final status alone is not proof of the full chain. See [`docs/n8n-audit-instrumentation.md`](docs/n8n-audit-instrumentation.md) for the event contract. Once those events are implemented, set `EVAL_REQUIRE_AUDIT_COMPLETION=true` so the runner waits for completion events rather than relying only on a settle grace period. For uncalibrated out-of-scope cases, the runner requires W1 and W2 completion but treats W3 as observed, not a hard pass/fail.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
# Optional Langfuse:
pip install -r requirements-observability.txt
# Optional DeepEval:
pip install -r requirements-deepeval.txt
```

Copy `.env.example` to `.env` and set:

- `EVAL_ENVIRONMENT=staging`
- `EVAL_ALLOW_LIVE=true` only after verifying the URL is a dedicated staging project
- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY` (keep secret; never commit it)
- `EVAL_CUSTOMER_ID` (dedicated synthetic customer row)
- `EVAL_CHANNEL` (valid value from your `conversations.channel` enum)

Use only synthetic test data and a test Slack destination. Do not run this against production. The service-role key bypasses normal RLS protections and must remain in a local secret store/environment.

## Step 1: validate locally without credentials

```bash
pip install -e .[dev]
customer-support-eval --dataset datasets/customer_support_eval_dataset_v2.json validate
pytest
```

or:

```bash
python -m customer_support_eval.cli --dataset datasets/customer_support_eval_dataset_v2.json validate
```

## Step 2: live smoke test first

After setting `.env`, run only one normal, one angry, and one order-not-found case:

```bash
customer-support-eval --dataset datasets/customer_support_eval_dataset_v2.json run --test-ids N01,F01,F21
```

Review `reports/latest_summary.json` and `reports/latest_case_results.csv`. The test runner requires the expected DB outputs to appear before its timeout.

## Step 3: full run

```bash
customer-support-eval --dataset datasets/customer_support_eval_dataset_v2.json run
```

The runner executes sequentially. This avoids concurrent duplicate-ticket and shared-resource races until idempotency has been verified.

## Optional observability

### Langfuse

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL`. The runner creates a trace/span per test case containing the synthetic message, test ID, conversation/message IDs, result and deterministic scores. The SDK is optional; without keys the run still works. This only instruments the evaluation harness. It does **not** auto-instrument n8n's internal nodes.

For n8n workflow-level traces, have W1/W2/W3 write structured events to `conversation_audit_logs.metadata`, including at least:

```json
{
  "message_id": "customer-message-uuid",
  "workflow": "W2",
  "action": "ai_response_saved",
  "execution_id": "n8n-execution-id"
}
```

### DeepEval

Install `deepeval`, configure its model provider, and set `EVAL_ENABLE_DEEPEVAL=true`. The runner will evaluate normal answerable cases only. Start with the four enabled RAG metrics; manually review the baseline before trusting model-graded scores. LLM-as-a-judge results are not ground truth and may vary with judge model/version.

## Limits / required review

1. Confirm actual W1 taxonomy labels, especially composite messages where multiple intents appear. The dataset labels the primary intent only.
2. The current database export has only 10 FAQ chunks. Multi-evidence examples are multiple FAQ chunks requested within one customer message; each listed chunk must be judged essential. This benchmark validates multi-evidence behavior over the supplied 10-chunk corpus, not production-scale retrieval.
3. Out-of-scope escalation depends on the actual W2 confidence calculation and threshold. Calibrate before treating these cases as fixed expected outcomes.
4. The runner waits for persisted Supabase outputs; it does not currently use the n8n Executions API. Exact W1/W2/W3 chain verification requires audit events.
5. `ai_response_sources.message_id` must refer to the triggering customer message, and `message_versions` must persist that customer `message_id` and `conversation_id` (the supplied Save AI Answer output showed both).
6. Use a separate test Slack channel to avoid notifying a real supervisor during test execution.

## Reports

Each live run writes:

- `reports/run_<uuid>.json`: raw collected outputs and per-case scores.
- `reports/latest_summary.json`: aggregate metrics.
- `reports/latest_case_results.csv`: reviewable per-case summary.
