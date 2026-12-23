export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export const DEMO_MODE = process.env.NEXT_PUBLIC_DEMO_MODE !== "false";

export interface Persona {
  persona_id: string;
  display_name: string;
  tier: string;
  blurb: string;
  example_prompts: string[];
}

export interface Customer {
  id: string;
  display_name: string;
  tier: string;
  persona_id: string | null;
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
  expires_at: string;
  customer: Customer;
}

interface ProblemBody {
  type?: string;
  title?: string;
  detail?: string;
  status?: number;
}

export interface SseEvent {
  event: string;
  data: {
    run_id?: string;
    text?: string;
    name?: string;
    ok?: boolean;
    message?: string;
    code?: string;
    retryable?: boolean;
    confirmation_id?: string;
    kind?: string;
    title?: string;
    order_number?: string;
    amount?: string;
    expires_at?: string;
    n?: number;
    chunk_id?: string;
    heading_path?: string;
    escalation_id?: string;
    created_at?: string;
    latency_ms?: number;
  };
}

export interface ConversationListItem {
  id: string;
  status: "open" | "escalated" | "closed" | string;
  summary: string | null;
  created_at: string;
  updated_at: string;
}

export interface ConversationMessage {
  id: string;
  role: "user" | "assistant" | "human_agent" | "system_note" | string;
  content: string;
  citations: {
    n: number;
    chunk_id: string;
    title: string;
    heading_path: string;
  }[];
  run_id: string | null;
  created_at: string;
}

export interface PendingConfirmationApi {
  id: string;
  kind: string;
  title: string;
  order_number?: string | null;
  amount?: string | null;
  expires_at: string;
}

export interface ConversationDetail extends ConversationListItem {
  messages: ConversationMessage[];
  pending_confirmation: PendingConfirmationApi | null;
}

export interface ConversationUpdateMessage {
  id: string;
  role: string;
  content: string;
  citations: Record<string, unknown>[];
  run_id: string | null;
  created_at: string;
}

export interface ConversationUpdates {
  conversation_id: string;
  status: string;
  messages: ConversationUpdateMessage[];
  next_since: string;
}

export interface PendingConfirmation {
  confirmation_id: string;
  kind: string;
  title: string;
  order_number?: string;
  amount?: string;
  expires_at: string;
}

export interface KbChunk {
  chunk_id: string;
  title: string;
  heading_path: string;
  source_path: string;
  text: string;
  doc_version: number;
}

export interface HealthResponse {
  status: string;
  version?: string;
}

export interface ReadyResponse {
  status: string;
  checks?: Record<string, string>;
}

export interface AdminIdentity {
  id: string;
  email: string;
  display_name: string;
  role: "admin" | "read_only";
}

export interface AdminLoginResponse {
  access_token: string;
  expires_at: string;
  admin: AdminIdentity;
}

export interface Escalation {
  id: string;
  conversation_id: string;
  run_id: string | null;
  reason_code: string;
  summary: string;
  status: "open" | "claimed" | "resolved";
  assigned_admin: string | null;
  claimed_at: string | null;
  resolved_at: string | null;
  resolution_note: string | null;
  created_at: string;
}

export interface AdminMessage {
  id: string;
  role: string;
  content: string;
  citations: Record<string, unknown>[];
  run_id: string | null;
  created_at: string;
}

export interface RunSummary {
  id: string;
  conversation_id: string;
  status: "running" | "completed" | "escalated" | "failed" | "blocked" | string;
  intent: string | null;
  confidence: number | null;
  sentiment: string | null;
  escalated: boolean;
  latency_ms: number | null;
  ttft_ms: number | null;
  prompt_tokens: number;
  completion_tokens: number;
  cost_usd_shadow: string;
  config_hash: string;
  langfuse_trace_id: string | null;
  error_code: string | null;
  started_at: string;
  ended_at: string | null;
}

export interface RunListResponse {
  items: RunSummary[];
  next_cursor: string | null;
}

export interface RunStep {
  ordinal: number;
  node: string;
  duration_ms: number;
  payload: Record<string, unknown>;
}

export interface RunToolCall {
  tool_name: string;
  outcome: "ok" | "denied" | "error" | string;
  duration_ms: number;
  deny_reason: string | null;
  args_masked: Record<string, unknown>;
  result_masked: Record<string, unknown> | null;
}

export interface RunChunk {
  chunk_id: string | null;
  title: string | null;
  heading_path: string | null;
  source_path: string | null;
  text: string;
  score: number | null;
  fused_score: number | null;
  dense_score: number | null;
  keyword_score: number | null;
}

export interface RunScores {
  c_intent: number | null;
  c_evidence: number | null;
  c_verify: number | null;
  combined: number | null;
}

export interface RunDetail extends RunSummary {
  steps: RunStep[];
  tool_calls: RunToolCall[];
  chunks: RunChunk[];
  scores: RunScores;
}

export interface KbDocument {
  id: string;
  source_path: string;
  title: string;
  version: number;
  status: "active" | "archived" | string;
  chunk_count: number;
  content_hash: string;
  created_at: string;
}

export interface EvalRunSummary {
  id: string;
  suite: string;
  dataset_version: string;
  config_hash: string;
  git_sha: string;
  status: string;
  summary: Record<string, unknown>;
  started_at: string;
  ended_at: string | null;
}

export interface EvalCaseResult {
  case_id: string;
  metric: string;
  score: number | null;
  passed: boolean;
  detail: Record<string, unknown>;
}

export interface EvalRunDetail extends EvalRunSummary {
  results: EvalCaseResult[];
}

export class ApiError extends Error {
  readonly status: number;
  readonly typeSlug: string | null;
  readonly retryAfterSeconds: number | null;

  constructor(
    message: string,
    status: number,
    typeSlug: string | null = null,
    retryAfterSeconds: number | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.typeSlug = typeSlug;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

async function toApiError(response: Response): Promise<ApiError> {
  let body: ProblemBody | null = null;
  try {
    body = (await response.json()) as ProblemBody;
  } catch {
    body = null;
  }
  const typeSlug = body?.type ? body.type.split("/").pop() ?? null : null;
  const retryHeader = response.headers.get("Retry-After");
  const retryAfter = retryHeader ? Number.parseInt(retryHeader, 10) : Number.NaN;
  const message =
    body?.detail ??
    body?.title ??
    `The request failed (${response.status}). Please try again.`;
  return new ApiError(
    message,
    response.status,
    typeSlug,
    Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : null,
  );
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, init);
  if (!response.ok) {
    throw await toApiError(response);
  }
  return (await response.json()) as T;
}

async function requestNoContent(path: string, init?: RequestInit): Promise<void> {
  const response = await fetch(`${API_URL}${path}`, init);
  if (!response.ok) {
    throw await toApiError(response);
  }
}

function adminHeaders(token: string): Record<string, string> {
  return { Authorization: `Bearer ${token}` };
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>("/healthz", { signal });
}

export function fetchReady(signal?: AbortSignal): Promise<ReadyResponse> {
  return request<ReadyResponse>("/readyz", { signal });
}

export function adminLogin(
  email: string,
  password: string,
): Promise<AdminLoginResponse> {
  return request<AdminLoginResponse>("/v1/admin/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
}

export function adminLogout(token: string): Promise<void> {
  return requestNoContent("/v1/admin/logout", {
    method: "POST",
    headers: adminHeaders(token),
  });
}

export async function fetchEscalations(
  token: string,
  statusFilter?: "open" | "claimed" | "resolved" | "all",
  signal?: AbortSignal,
): Promise<Escalation[]> {
  const params = new URLSearchParams({ limit: "100" });
  if (statusFilter && statusFilter !== "all") {
    params.set("status", statusFilter);
  }
  const result = await request<{ items: Escalation[] }>(
    `/v1/admin/escalations?${params.toString()}`,
    { headers: adminHeaders(token), signal },
  );
  return result.items;
}

export function claimEscalation(
  token: string,
  escalationId: string,
): Promise<Escalation> {
  return request<Escalation>(`/v1/admin/escalations/${escalationId}/claim`, {
    method: "POST",
    headers: adminHeaders(token),
  });
}

export function replyToEscalation(
  token: string,
  escalationId: string,
  message: string,
): Promise<AdminMessage> {
  return request<AdminMessage>(`/v1/admin/escalations/${escalationId}/reply`, {
    method: "POST",
    headers: { ...adminHeaders(token), "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
  });
}

export function resolveEscalation(
  token: string,
  escalationId: string,
  note: string,
): Promise<Escalation> {
  return request<Escalation>(`/v1/admin/escalations/${escalationId}/resolve`, {
    method: "POST",
    headers: { ...adminHeaders(token), "Content-Type": "application/json" },
    body: JSON.stringify({ note }),
  });
}

export function fetchAdminConversationMessages(
  token: string,
  conversationId: string,
  signal?: AbortSignal,
): Promise<AdminMessage[]> {
  return request<{ items: AdminMessage[] }>(
    `/v1/admin/conversations/${conversationId}/messages`,
    { headers: adminHeaders(token), signal },
  ).then((res) => res.items);
}

export interface RunQueryParams {
  status?: string;
  intent?: string;
  escalated?: string;
  since?: string;
  until?: string;
  limit?: number;
  cursor?: string | null;
}

export function fetchRuns(
  token: string,
  query: RunQueryParams = {},
  signal?: AbortSignal,
): Promise<RunListResponse> {
  const params = new URLSearchParams();
  params.set("limit", String(query.limit ?? 50));
  if (query.status) params.set("status", query.status);
  if (query.intent?.trim()) params.set("intent", query.intent.trim());
  if (query.escalated === "true" || query.escalated === "false") {
    params.set("escalated", query.escalated);
  }
  if (query.since) params.set("since", new Date(query.since).toISOString());
  if (query.until) params.set("until", new Date(query.until).toISOString());
  if (query.cursor) params.set("cursor", query.cursor);

  return request<RunListResponse>(`/v1/admin/runs?${params.toString()}`, {
    headers: adminHeaders(token),
    signal,
  });
}

export function fetchRunDetail(
  token: string,
  runId: string,
  signal?: AbortSignal,
): Promise<RunDetail> {
  return request<RunDetail>(`/v1/admin/runs/${runId}`, {
    headers: adminHeaders(token),
    signal,
  });
}

export async function fetchKbDocuments(
  token: string,
  statusFilter?: string,
  signal?: AbortSignal,
): Promise<KbDocument[]> {
  const params = new URLSearchParams();
  if (statusFilter && statusFilter !== "all") {
    params.set("status", statusFilter);
  }
  const qs = params.toString() ? `?${params.toString()}` : "";
  const result = await request<{ items: KbDocument[] }>(
    `/v1/admin/kb/documents${qs}`,
    { headers: adminHeaders(token), signal },
  );
  return result.items;
}

export function uploadKbDocument(
  token: string,
  file: File,
  title?: string,
): Promise<KbDocument> {
  const form = new FormData();
  form.append("file", file);
  if (title?.trim()) {
    form.append("title", title.trim());
  }
  return request<KbDocument>("/v1/admin/kb/documents", {
    method: "POST",
    headers: adminHeaders(token),
    body: form,
  });
}

export function archiveKbDocument(
  token: string,
  documentId: string,
): Promise<void> {
  return requestNoContent(`/v1/admin/kb/documents/${documentId}`, {
    method: "DELETE",
    headers: adminHeaders(token),
  });
}

export function reindexKb(
  token: string,
): Promise<{ status: string; chunks?: number }> {
  return request<{ status: string; chunks?: number }>("/v1/admin/kb/reindex", {
    method: "POST",
    headers: adminHeaders(token),
  });
}

export async function fetchEvalRuns(
  token: string,
  signal?: AbortSignal,
): Promise<EvalRunSummary[]> {
  const result = await request<{ items: EvalRunSummary[] }>("/v1/admin/evals", {
    headers: adminHeaders(token),
    signal,
  });
  return result.items;
}

export function fetchEvalRunDetail(
  token: string,
  evalRunId: string,
  signal?: AbortSignal,
): Promise<EvalRunDetail> {
  return request<EvalRunDetail>(`/v1/admin/evals/${evalRunId}`, {
    headers: adminHeaders(token),
    signal,
  });
}

export function fetchPersonas(signal?: AbortSignal): Promise<Persona[]> {
  return request<Persona[]>("/v1/personas", { signal });
}

export function demoLogin(personaId: string): Promise<LoginResponse> {
  return request<LoginResponse>("/v1/auth/demo-login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ persona_id: personaId }),
  });
}

export async function createConversation(token: string): Promise<string> {
  const conversation = await request<{ id: string }>("/v1/conversations", {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
  });
  return conversation.id;
}

export function listConversations(
  token: string,
  limit = 20,
  signal?: AbortSignal,
): Promise<{ items: ConversationListItem[]; next_cursor: string | null }> {
  return request<{ items: ConversationListItem[]; next_cursor: string | null }>(
    `/v1/conversations?limit=${limit}`,
    {
      headers: { Authorization: `Bearer ${token}` },
      signal,
    },
  );
}

export function getConversation(
  token: string,
  conversationId: string,
  signal?: AbortSignal,
): Promise<ConversationDetail> {
  return request<ConversationDetail>(`/v1/conversations/${conversationId}`, {
    headers: { Authorization: `Bearer ${token}` },
    signal,
  });
}

export function getKbChunk(
  token: string,
  chunkId: string,
  signal?: AbortSignal,
): Promise<KbChunk> {
  return request<KbChunk>(`/v1/kb/chunks/${chunkId}`, {
    headers: { Authorization: `Bearer ${token}` },
    signal,
  });
}

export function getConversationUpdates(
  token: string,
  conversationId: string,
  since?: string | null,
  signal?: AbortSignal,
): Promise<ConversationUpdates> {
  const query = since ? `?since=${encodeURIComponent(since)}` : "";
  return request<ConversationUpdates>(
    `/v1/conversations/${conversationId}/updates${query}`,
    {
      headers: { Authorization: `Bearer ${token}` },
      signal,
    },
  );
}

export async function streamMessage(
  token: string,
  conversationId: string,
  text: string,
  signal?: AbortSignal,
): Promise<AsyncGenerator<SseEvent>> {
  const response = await fetch(
    `${API_URL}/v1/conversations/${conversationId}/messages`,
    {
      method: "POST",
      headers: {
        Accept: "text/event-stream",
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ text }),
      signal,
    },
  );
  if (!response.ok) {
    throw await toApiError(response);
  }
  return readSse(response);
}

export async function confirmWrite(
  token: string,
  conversationId: string,
  confirmationId: string,
  decision: "approve" | "decline",
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<AsyncGenerator<SseEvent>> {
  const response = await fetch(
    `${API_URL}/v1/conversations/${conversationId}/confirm`,
    {
      method: "POST",
      headers: {
        Accept: "text/event-stream",
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
        "Idempotency-Key": idempotencyKey,
      },
      body: JSON.stringify({
        confirmation_id: confirmationId,
        decision,
      }),
      signal,
    },
  );
  if (!response.ok) {
    throw await toApiError(response);
  }
  return readSse(response);
}

function parseBlock(block: string): SseEvent | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) {
      event = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      data.push(line.slice("data:".length).trimStart());
    }
  }
  if (!data.length) {
    return null;
  }
  const raw = data.join("\n");
  try {
    return { event, data: JSON.parse(raw) as SseEvent["data"] };
  } catch {
    return null;
  }
}

async function* readSse(response: Response): AsyncGenerator<SseEvent> {
  if (!response.body) {
    throw new ApiError("The server returned an empty stream.", 502);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      const event = parseBlock(block);
      if (event) {
        yield event;
      }
    }
  }

  const tail = parseBlock(buffer);
  if (tail) {
    yield tail;
  }
}
