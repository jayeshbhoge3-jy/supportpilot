export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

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
  };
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

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function problemMessage(response: Response): Promise<string> {
  let body: ProblemBody | null = null;
  try {
    body = (await response.json()) as ProblemBody;
  } catch {
    body = null;
  }
  return (
    body?.detail ??
    body?.title ??
    `The request failed (${response.status}). Please try again.`
  );
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, init);
  if (!response.ok) {
    throw new ApiError(await problemMessage(response), response.status);
  }
  return (await response.json()) as T;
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
    throw new ApiError(await problemMessage(response), response.status);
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
    throw new ApiError(await problemMessage(response), response.status);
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
