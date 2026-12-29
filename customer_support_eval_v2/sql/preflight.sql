-- 1) Verify the exact chunk snapshot used by dataset v2.
SELECT
    id AS chunk_id,
    article_id,
    chunk_reference,
    chunk_index,
    embedding IS NOT NULL AS has_embedding,
    vector_dims(embedding) AS embedding_dimensions
FROM public.faq_chunks
ORDER BY chunk_reference;

-- 2) Verify the synthetic customer exists before running the test suite.
-- Replace the UUID with EVAL_CUSTOMER_ID from your local .env.
SELECT id, full_name
FROM public.customers
WHERE id = 'REPLACE_WITH_SYNTHETIC_CUSTOMER_UUID';

-- 3) Confirm the reserved fake order numbers do not exist.
SELECT order_number
FROM public.orders
WHERE order_number::text IN (
  '999991','999992','999993','999994','999995',
  '999996','999997','999998','999999','999990'
);

-- 4) Inspect the result records for one completed evaluation message.
-- Replace the message UUID with the ID returned by the Python runner.
SELECT
    ars.message_id,
    ars.rank,
    ars.similarity_score,
    fc.id AS chunk_id,
    fc.article_id,
    fc.chunk_reference,
    fc.content
FROM public.ai_response_sources ars
JOIN public.faq_chunks fc ON fc.id = ars.chunk_id
WHERE ars.message_id = 'REPLACE_WITH_CUSTOMER_MESSAGE_UUID'
ORDER BY ars.rank;

-- 5) Inspect the generated response linked to the same message and conversation.
SELECT id, conversation_id, message_id, version_number, content, author_type, created_at
FROM public.message_versions
WHERE message_id = 'REPLACE_WITH_CUSTOMER_MESSAGE_UUID'
ORDER BY created_at DESC;

-- 6) Inspect tickets and workflow audit events.
SELECT * FROM public.tickets
WHERE conversation_id = 'REPLACE_WITH_CONVERSATION_UUID'
ORDER BY created_at;

SELECT * FROM public.conversation_audit_logs
WHERE conversation_id = 'REPLACE_WITH_CONVERSATION_UUID'
ORDER BY created_at;
