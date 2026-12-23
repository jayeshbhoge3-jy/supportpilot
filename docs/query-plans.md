# SupportPilot PostgreSQL Query Plans & Index Design

All relational hot paths in `src/supportpilot/adapters/db/` are backed by explicit B-tree, unique, and partial indexes declared in `src/supportpilot/adapters/db/models.py`.

## Hot Queries and Supporting Indexes

1. **Recent Orders for a Customer (`list_recent_views`)**
   - Query: `SELECT * FROM orders WHERE customer_id = $1 ORDER BY placed_at DESC LIMIT $2`
   - Supporting index: `orders_customer_placed_idx` on `orders (customer_id, placed_at DESC)` — backward/forward index-only prefix scan with zero sort step.

2. **Customer Conversations List (Keyset Cursor Pagination)**
   - Query: `SELECT * FROM conversations WHERE customer_id = $1 AND (updated_at, id) < ($2, $3) ORDER BY updated_at DESC, id DESC LIMIT $4`
   - Supporting index: `conversations_customer_idx` on `conversations (customer_id, updated_at DESC)` — avoids `OFFSET` drift and keeps page fetch O(log N + limit).

3. **Turn Context History & Escalation Updates Poll**
   - Query: `SELECT * FROM messages WHERE conversation_id = $1 AND created_at > $2 ORDER BY created_at ASC, id ASC`
   - Supporting index: `messages_conv_created_idx` on `messages (conversation_id, created_at)`.

4. **Pending Confirmation Expiration on New Turn**
   - Query: `UPDATE confirmations SET status = 'expired' WHERE conversation_id = $1 AND status = 'pending'`
   - Supporting index: `confirmations_conv_idx` on `confirmations (conversation_id, created_at DESC)`.

5. **Admin Escalation Queue (Open / Claimed vs Resolved)**
   - Query: `SELECT * FROM escalations WHERE status <> 'resolved' ORDER BY created_at ASC LIMIT $1`
   - Supporting partial index: `escalations_open_idx` on `escalations (created_at) WHERE status <> 'resolved'` — keeps the active queue tiny regardless of total historical escalations.

6. **Admin Runs Explorer & Run Detail Waterfall**
   - List query (keyset paginated): `SELECT * FROM agent_runs [WHERE status = $1] ORDER BY started_at DESC, id DESC LIMIT $2`
   - Supporting indexes:
     - `agent_runs_started_idx` on `agent_runs (started_at DESC)`
     - Partial index `agent_runs_status_idx` on `agent_runs (status) WHERE status <> 'completed'` for non-completed run filters (`escalated`, `failed`, `blocked`, `running`).
     - Detail steps: `agent_steps_run_ordinal` unique `(run_id, ordinal)`
     - Detail tool calls: `tool_calls_run_idx` on `tool_calls (run_id)`

7. **KB Chunk Hydration & Retention Sweeps**
   - Chunk hydration after hybrid search: primary-key batch `WHERE id = ANY($1)` plus `kb_chunks_document_idx` on `kb_chunks (document_id)` and `kb_documents_path_version` unique `(source_path, version)`.
   - Retention / idempotency cleanup: `idempotency_keys_expires_idx` on `idempotency_keys (expires_at)`.
   - Admin audit timeline: `audit_log_entity_idx` on `audit_log (entity_type, entity_id, created_at DESC)`.

## Capturing Live `EXPLAIN (ANALYZE, BUFFERS)` Plans

With the Docker PostgreSQL service running (`docker compose up -d --wait postgres`):

```bash
docker compose exec postgres psql -U supportpilot -d supportpilot -c \
  "EXPLAIN (ANALYZE, BUFFERS) SELECT * FROM agent_runs ORDER BY started_at DESC LIMIT 50;"
```
