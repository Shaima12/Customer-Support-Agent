# Customer Support AI Evaluation Plan — v2.1.0

## Objective

Evaluate the actual customer-support application end to end while keeping Supabase as the source of truth for persisted application outputs. The Python harness writes one synthetic customer message into a fresh conversation, letting the existing Supabase database trigger invoke the real W1 workflow.

## Dataset design

60 cases total:

| Group | Cases | Purpose |
|---|---:|---|
| Normal, single-evidence | 10 | One exact gold FAQ chunk |
| Normal, two-evidence | 10 | Two exact gold FAQ chunks required |
| Normal, three-evidence | 10 | Three exact gold FAQ chunks required |
| Angry customer | 10 | W1 → W3 escalation |
| Out of scope / low RAG confidence | 10 | W1 → W2; W3/ticket observed conditionally after threshold calibration |
| Order not found | 10 | W1 direct ticket branch |

The 10 gold chunks are taken from the uploaded database snapshot. The canonical match key is `faq_chunks.id`; `chunk_reference` values A1–A10 are human-readable labels. Each chunk has a content SHA-256 hash in the dataset so the live preflight can detect stale knowledge-base content.

The normal multi-evidence messages are multi-part customer requests. Every chunk in a gold set is annotated as required evidence. The 2-chunk and 3-chunk combinations are unique within their respective groups.

## Data flow

```text
pytest / Python runner
  -> create new conversations row
  -> insert one messages row (sender_type=customer)
  -> existing DB trigger POSTs message-created to W1
  -> W1 routes to W2, W3, or direct order-not-found ticket path
  -> n8n persists classification, answer, sources, ticket and status
  -> Python polls Supabase until expected persisted state appears
  -> Python joins ai_response_sources.chunk_id to faq_chunks.id
  -> deterministic evaluation + optional DeepEval
  -> JSON/CSV report + optional Langfuse trace and scores
```

No direct call to W1 is made by the runner. Each test case uses a new conversation and one customer message. The returned `message_id` is the primary correlation key; `conversation_id` is the isolation key.

## Metrics

### Classification (all 60)

- Language accuracy.
- Intent accuracy and macro-F1.
- Sentiment accuracy and macro-F1.
- Queue accuracy and macro-F1.
- Order-reference exact-match accuracy.

Composite RAG questions have one primary intent label because the current W1 schema is single-intent. Those labels should be reviewed against the production W1 prompt before they are treated as strict gold labels.

### Retrieval (30 normal answerable)

For each case, compare ranked `ai_response_sources.chunk_id` values with the complete gold chunk-ID set:

- Precision@3: relevant retrieved chunks divided by 3; missing result slots count as misses.
- Recall@3: relevant retrieved chunks divided by the number of gold relevant chunks.
- Hit@3: at least one gold chunk appears in top 3.
- MRR@3: reciprocal rank of the first relevant result.
- nDCG@3: ranking quality using relevance grades.

Metrics are also reported separately for one-, two-, and three-evidence cases. Out-of-scope cases have no gold chunks; do not calculate Recall@3 for them. Instead inspect max retrieved similarity and whether the configured abstention/escalation path is triggered.

### Generation (30 normal answerable)

Optional DeepEval metrics:

- Faithfulness.
- Answer relevancy.
- Contextual precision.
- Contextual recall.

Use the retrieved `faq_chunks.content` as retrieval context and the non-empty, source-derived gold FAQ answer text (combined for multi-evidence cases) as the reference answer. For English/Arabic single-evidence cases, the reference answer is translated to the message language while preserving the source facts. LLM-as-a-judge is a signal, not ground truth; manually review the baseline and record judge model/version.

### Failure handling

- Angry: expected W1 → W3, escalated conversation, one ticket.
- Out of scope: W1 → W2 is required; W3 and ticket creation are recorded as observed outcomes. After calibrating the W2 confidence threshold, promote the candidate W1 → W2 → W3 path to a strict expectation.
- Order not found: expected order reference extraction, no matching order, exactly one ticket with reason `Order not found`; no W3 requirement.

### Reliability and observability

- Completion / timeout rate.
- Trigger-to-final-persisted-state latency, p50 and p95.
- Ticket precision/recall/F1 and duplicate-ticket checks.
- Workflow-chain exact match, only when audit events exist.
- W1/W2/W3 execution durations, only when paired `workflow_started` and `workflow_completed` audit events exist.
- Actual retrieved similarity distribution by scenario.
- Optional model usage/cost only when provider usage is available; never infer token counts or cost from response text.

## Tool choices

- pytest: execution orchestration, fixtures and regression tests.
- httpx/PostgREST adapter: insert messages and query Supabase outputs.
- scikit-learn: classification metrics/confusion matrices.
- Custom Python IR metrics: exact chunk-ID retrieval scoring (deterministic and cheap).
- DeepEval (optional): judge-based RAG answer evaluation.
- Langfuse Python SDK v5 (optional): evaluation traces and numeric scores.

Langfuse traces describe the evaluation harness and collected application outputs. They do not automatically instrument internal n8n nodes. W1/W2/W3 need to emit structured Supabase audit events for exact chain and per-workflow duration evidence.

## Run safety

Only run against a dedicated staging Supabase project with synthetic customer data and a test Slack destination. The runner requires `EVAL_ENVIRONMENT=staging` and `EVAL_ALLOW_LIVE=true`. The Supabase service-role key is privileged and must remain in a local `.env` file or secret manager; do not commit it.

Before running, the preflight:

1. Confirms all ten expected chunk IDs still exist.
2. Confirms article IDs, chunk references and content SHA-256 hashes match this dataset snapshot.
3. Confirms the live `faq_chunks` corpus contains exactly the ten snapshot chunk IDs (new or removed chunks invalidate this dataset version).
4. Confirms the ten reserved fake order numbers do not exist.

Run one normal, one angry and one order-not-found smoke test before the full 60-case run.

## Limitations

- The KB snapshot contains only 10 chunks. This benchmark checks functional multi-evidence retrieval over a small known corpus; it is not a large-corpus retrieval benchmark.
- The dataset is manually curated. Gold relevance and primary intent labels need review by someone who owns the support policies and W1 taxonomy.
- Out-of-scope routing depends on the real W2 confidence calculation and threshold. Calibrate it using observed similarity scores.
- The live system was not executed during package creation because the runtime did not have the user's staging Supabase URL, service-role key, synthetic customer ID or valid channel enum value. Offline dataset validation and unit tests were run successfully.
