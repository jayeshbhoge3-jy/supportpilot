"use client";

import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import {
  ApiError,
  confirmWrite,
  createConversation,
  demoLogin,
  fetchPersonas,
  getConversationUpdates,
  getKbChunk,
  streamMessage,
} from "@/lib/api";
import type {
  Customer,
  KbChunk,
  PendingConfirmation,
  Persona,
  SseEvent,
} from "@/lib/api";

interface ToolChip {
  id: string;
  name: string;
  ok: boolean | null;
}

interface Citation {
  n: number;
  chunk_id: string;
  title: string;
  heading_path: string;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "human_agent";
  content: string;
  tools: ToolChip[];
  citations: Citation[];
  streaming: boolean;
}

interface Session {
  token: string;
  conversationId: string;
  customer: Customer;
}

interface ConfirmationState extends PendingConfirmation {
  assistantId: string;
}

const TOOL_LABELS: Record<string, string> = {
  lookup_order: "Looking up order",
  list_recent_orders: "Checking recent orders",
  check_refund_eligibility: "Checking refund eligibility",
  request_refund: "Issuing refund",
  create_ticket: "Creating ticket",
  get_ticket: "Checking ticket",
};

function toolLabel(name: string): string {
  return TOOL_LABELS[name] ?? name.replaceAll("_", " ");
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return "Something went wrong. Please try again.";
}

export default function Chat() {
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [personaError, setPersonaError] = useState<string | null>(null);
  const [loadingPersonas, setLoadingPersonas] = useState(true);
  const [selected, setSelected] = useState<Persona | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [starting, setStarting] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [handoff, setHandoff] = useState<string | null>(null);
  const [handoffSince, setHandoffSince] = useState<string | null>(null);
  const [confirmation, setConfirmation] = useState<ConfirmationState | null>(
    null,
  );
  const [deciding, setDeciding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [chunk, setChunk] = useState<KbChunk | null>(null);
  const [chunkError, setChunkError] = useState<string | null>(null);
  const [chunkLoading, setChunkLoading] = useState(false);

  const counter = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const drawerAbortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const drawerCloseRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchPersonas(controller.signal)
      .then((data) => {
        setPersonas(data);
        setLoadingPersonas(false);
      })
      .catch((cause: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setPersonaError(messageOf(cause));
        setLoadingPersonas(false);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, handoff]);

  // PRD 6.5: after handoff, poll for human-agent replies every 5 seconds.
  useEffect(() => {
    if (!handoff || !session) {
      return;
    }
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let cursor = handoffSince;
    const controller = new AbortController();
    const activeSession = session;

    async function poll() {
      try {
        const updates = await getConversationUpdates(
          activeSession.token,
          activeSession.conversationId,
          cursor,
          controller.signal,
        );
        if (cancelled) {
          return;
        }
        cursor = updates.next_since;
        const incoming = updates.messages.filter(
          (message) => message.role === "human_agent",
        );
        if (incoming.length > 0) {
          setMessages((previous) => {
            const existing = new Set(previous.map((message) => message.id));
            const additions: ChatMessage[] = incoming
              .filter((message) => !existing.has(`agent-${message.id}`))
              .map((message) => ({
                id: `agent-${message.id}`,
                role: "human_agent",
                content: message.content,
                tools: [],
                citations: [],
                streaming: false,
              }));
            return additions.length > 0 ? [...previous, ...additions] : previous;
          });
        }
      } catch {
        // Ignore transient polling failures; the next tick retries.
      } finally {
        if (!cancelled) {
          timer = setTimeout(() => void poll(), 5_000);
        }
      }
    }

    timer = setTimeout(() => void poll(), 5_000);
    return () => {
      cancelled = true;
      controller.abort();
      if (timer) {
        clearTimeout(timer);
      }
    };
  }, [handoff, handoffSince, session]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      drawerAbortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!activeCitation) {
      return;
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        drawerAbortRef.current?.abort();
        setActiveCitation(null);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    drawerCloseRef.current?.focus();
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeCitation]);

  function nextId(prefix: string): string {
    counter.current += 1;
    return `${prefix}-${counter.current}`;
  }

  function openCitation(citation: Citation) {
    if (!session) {
      return;
    }
    drawerAbortRef.current?.abort();
    const controller = new AbortController();
    drawerAbortRef.current = controller;
    setActiveCitation(citation);
    setChunk(null);
    setChunkError(null);
    setChunkLoading(true);
    getKbChunk(session.token, citation.chunk_id, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          setChunk(data);
          setChunkLoading(false);
        }
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) {
          setChunkError(messageOf(cause));
          setChunkLoading(false);
        }
      });
  }

  function closeCitation() {
    drawerAbortRef.current?.abort();
    drawerAbortRef.current = null;
    setActiveCitation(null);
  }

  async function startChat(persona: Persona) {
    if (starting) {
      return;
    }
    setStarting(true);
    setError(null);
    setHandoff(null);
    setHandoffSince(null);
    try {
      const login = await demoLogin(persona.persona_id);
      const conversationId = await createConversation(login.access_token);
      setSession({
        token: login.access_token,
        conversationId,
        customer: login.customer,
      });
      setSelected(persona);
      setMessages([]);
      setInput("");
      closeCitation();
    } catch (cause) {
      setError(messageOf(cause));
    } finally {
      setStarting(false);
    }
  }

  function handleEvent(
    event: SseEvent,
    assistantId: string,
  ) {
    if (event.event === "token" && event.data.text) {
      const text = event.data.text;
      setMessages((previous) =>
        previous.map((message) =>
          message.id === assistantId
            ? { ...message, content: message.content + text }
            : message,
        ),
      );
    } else if (event.event === "tool_start" && event.data.name) {
      const name = event.data.name;
      const chip: ToolChip = { id: nextId("tool"), name, ok: null };
      setMessages((previous) =>
        previous.map((message) =>
          message.id === assistantId
            ? { ...message, tools: [...message.tools, chip] }
            : message,
        ),
      );
    } else if (event.event === "tool_end" && event.data.name) {
      const name = event.data.name;
      const ok = event.data.ok ?? true;
      setMessages((previous) =>
        previous.map((message) => {
          if (message.id !== assistantId) {
            return message;
          }
          const index = message.tools.findLastIndex(
            (tool) => tool.name === name && tool.ok === null,
          );
          if (index < 0) {
            return message;
          }
          const tools = message.tools.map((tool, position) =>
            position === index ? { ...tool, ok } : tool,
          );
          return { ...message, tools };
        }),
      );
    } else if (event.event === "confirm_required" && event.data.confirmation_id) {
      setConfirmation({
        confirmation_id: event.data.confirmation_id,
        kind: event.data.kind ?? "refund",
        title: event.data.title ?? "Confirm this request",
        order_number: event.data.order_number,
        amount: event.data.amount,
        expires_at: event.data.expires_at ?? "",
        assistantId,
      });
    } else if (
      event.event === "citation" &&
      typeof event.data.n === "number" &&
      event.data.chunk_id
    ) {
      const citation: Citation = {
        n: event.data.n,
        chunk_id: event.data.chunk_id,
        title: event.data.title ?? "Policy source",
        heading_path: event.data.heading_path ?? "",
      };
      setMessages((previous) =>
        previous.map((message) => {
          if (
            message.id !== assistantId ||
            message.citations.some((item) => item.n === citation.n)
          ) {
            return message;
          }
          return { ...message, citations: [...message.citations, citation] };
        }),
      );
    } else if (event.event === "handoff") {
      setHandoff(
        event.data.message ??
          "A teammate will pick this up. They can see the conversation.",
      );
      setHandoffSince(event.data.created_at ?? new Date().toISOString());
    } else if (event.event === "error") {
      setError(
        "The agent hit a problem finishing that turn. Please try again.",
      );
      setMessages((previous) =>
        previous.map((message) =>
          message.id === assistantId && !message.content
            ? {
                ...message,
                content: "I couldn't complete that. Please try again.",
              }
            : message,
        ),
      );
    }
  }

  async function send(text: string) {
    const trimmed = text.trim();
    if (!trimmed || !session || streaming) {
      return;
    }

    const userMessage: ChatMessage = {
      id: nextId("user"),
      role: "user",
      content: trimmed,
      tools: [],
      citations: [],
      streaming: false,
    };
    const assistantId = nextId("assistant");
    const assistantMessage: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      tools: [],
      citations: [],
      streaming: true,
    };

    setMessages((previous) => [...previous, userMessage, assistantMessage]);
    setInput("");
    setError(null);
    setHandoff(null);
    setConfirmation(null);
    closeCitation();
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const events = await streamMessage(
        session.token,
        session.conversationId,
        trimmed,
        controller.signal,
      );
      for await (const event of events) {
        handleEvent(event, assistantId);
      }
    } catch (cause) {
      if (!controller.signal.aborted) {
        setError(messageOf(cause));
        setMessages((previous) =>
          previous.map((message) =>
            message.id === assistantId && !message.content
              ? {
                  ...message,
                  content: "I couldn't complete that. Please try again.",
                }
              : message,
          ),
        );
      }
    } finally {
      setStreaming(false);
      setMessages((previous) =>
        previous.map((message) =>
          message.id === assistantId
            ? { ...message, streaming: false }
            : message,
        ),
      );
      abortRef.current = null;
    }
  }

  async function decide(decision: "approve" | "decline") {
    if (!session || !confirmation || deciding || streaming) {
      return;
    }
    const active = confirmation;
    setDeciding(true);
    setError(null);
    setHandoff(null);
    setMessages((previous) =>
      previous.map((message) =>
        message.id === active.assistantId
          ? { ...message, streaming: true }
          : message,
      ),
    );

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const events = await confirmWrite(
        session.token,
        session.conversationId,
        active.confirmation_id,
        decision,
        crypto.randomUUID(),
        controller.signal,
      );
      for await (const event of events) {
        handleEvent(event, active.assistantId);
      }
    } catch (cause) {
      if (!controller.signal.aborted) {
        setError(messageOf(cause));
      }
    } finally {
      setDeciding(false);
      setConfirmation(null);
      setMessages((previous) =>
        previous.map((message) =>
          message.id === active.assistantId
            ? { ...message, streaming: false }
            : message,
        ),
      );
      abortRef.current = null;
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void send(input);
  }

  function resetToPicker() {
    abortRef.current?.abort();
    setSession(null);
    setSelected(null);
    setMessages([]);
    setHandoff(null);
    setHandoffSince(null);
    setConfirmation(null);
    closeCitation();
    setDeciding(false);
    setError(null);
    setInput("");
    setStreaming(false);
  }

  const suggestions = selected?.example_prompts ?? [];

  function renderText(message: ChatMessage) {
    if (message.citations.length === 0) {
      return message.content;
    }
    const byNumber = new Map(
      message.citations.map((citation) => [citation.n, citation]),
    );
    return message.content.split(/(\[\d+\])/g).map((part, index) => {
      const match = /^\[(\d+)\]$/.exec(part);
      if (!match) {
        return part;
      }
      const citation = byNumber.get(Number(match[1]));
      if (!citation) {
        return part;
      }
      return (
        <button
          key={`${message.id}-citation-${index}`}
          type="button"
          className="citation-marker"
          data-testid="citation-marker"
          aria-label={`Open source ${citation.n}: ${citation.title}`}
          title={`${citation.title} · ${citation.heading_path}`}
          onClick={() => openCitation(citation)}
        >
          [{citation.n}]
        </button>
      );
    });
  }

  return (
    <div className="shell">
      <aside className="rail">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            SP
          </span>
          <div>
            <p className="brand-name">SupportPilot</p>
            <p className="brand-sub">Northlane Store</p>
          </div>
        </div>

        <div className="rail-status">
          <span className="dot" aria-hidden="true" />
          Agent online · demo mode
        </div>

        {session ? (
          <div className="persona-card">
            <p className="eyebrow">Signed in as</p>
            <p className="persona-name">{session.customer.display_name}</p>
            <p className="persona-meta">
              {session.customer.tier} tier · {selected?.persona_id}
            </p>
            <button className="text-button" type="button" onClick={resetToPicker}>
              Change customer
            </button>
          </div>
        ) : (
          <p className="rail-copy">
            Choose a demo customer to see how the agent handles order questions,
            PII, refunds and handoffs.
          </p>
        )}

        <div className="rail-spacer" />

        {session ? (
          <button
            className="secondary-button"
            type="button"
            onClick={() => {
              if (selected) {
                void startChat(selected);
              }
            }}
            disabled={starting || streaming || deciding || !selected}
          >
            New conversation
          </button>
        ) : null}

        <p className="rail-foot">
          Demo data only. No real orders, cards or addresses.
        </p>
      </aside>

      <main className="console">
        <header className="console-head">
          <div>
            <p className="eyebrow">Customer support</p>
            <h1>{session ? "How can we help?" : "Test the support agent"}</h1>
          </div>
          <span className="pill">LangGraph · SSE</span>
        </header>

        {error ? (
          <div className="banner banner-error" data-testid="error-banner">
            {error}
          </div>
        ) : null}

        {!session ? (
          <section className="picker" aria-label="Choose a demo customer">
            <p className="lede">
              Pick a customer. Each one exercises a different part of the agent:
              clean order lookups, refund windows, high-value orders and unhappy
              customers.
            </p>

            {loadingPersonas ? (
              <div className="persona-grid" aria-busy="true">
                {[0, 1, 2, 3, 4].map((key) => (
                  <div className="persona-skeleton" key={key} />
                ))}
              </div>
            ) : null}

            {personaError ? (
              <div className="banner">
                Can&apos;t reach the API at {`${process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"}`}.
                Start it with <code>make dev</code>, then reload this page.
              </div>
            ) : null}

            <div className="persona-grid">
              {personas.map((persona) => {
                const active = selected?.persona_id === persona.persona_id;
                return (
                  <button
                    key={persona.persona_id}
                    type="button"
                    className={`persona-option${active ? " active" : ""}`}
                    data-testid={`persona-${persona.persona_id}`}
                    aria-pressed={active}
                    onClick={() => setSelected(persona)}
                  >
                    <span className="persona-top">
                      <span className="persona-name">{persona.display_name}</span>
                      <span className="tier">{persona.tier}</span>
                    </span>
                    <span className="persona-blurb">{persona.blurb}</span>
                    <span className="persona-example">
                      “{persona.example_prompts[0]}”
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="picker-foot">
              <p>
                The demo login issues a short-lived customer token. Orders are
                scoped to that customer in SQL.
              </p>
              <button
                className="primary-button"
                type="button"
                data-testid="start-chat"
                disabled={!selected || starting}
                onClick={() => selected && void startChat(selected)}
              >
                {starting ? "Starting…" : "Start conversation"}
              </button>
            </div>
          </section>
        ) : (
          <section className="chat" aria-label="Support conversation">
            <div className="messages" aria-live="polite">
              {messages.length === 0 ? (
                <div className="empty">
                  <p className="empty-title">
                    Ask {session.customer.display_name.split(" ")[0]} something.
                  </p>
                  <p className="empty-copy">
                    Order numbers from the demo data work best. Try a suggestion
                    below.
                  </p>
                </div>
              ) : null}

              {messages.map((message) => (
                <article
                  key={message.id}
                  className={`message message-${message.role}`}
                  data-testid={
                    message.role === "assistant"
                      ? "message-assistant"
                      : message.role === "human_agent"
                        ? "message-human-agent"
                        : "message-user"
                  }
                >
                  <p className="message-role">
                    {message.role === "user"
                      ? session.customer.display_name
                      : message.role === "human_agent"
                        ? "Teammate"
                        : "SupportPilot"}
                  </p>
                  {message.tools.length > 0 ? (
                    <div className="tools">
                      {message.tools.map((tool) => (
                        <span
                          className={`tool-chip${
                            tool.ok === null ? " pending" : ""
                          }${tool.ok === false ? " failed" : ""}`}
                          key={tool.id}
                          data-testid="tool-chip"
                        >
                          <span className="tool-dot" aria-hidden="true" />
                          {toolLabel(tool.name)}
                          {tool.ok === false ? " · not found" : ""}
                        </span>
                      ))}
                    </div>
                  ) : null}
                  {message.content ? (
                    <p className="message-text">{renderText(message)}</p>
                  ) : message.streaming ? (
                    <span className="typing" aria-label="Agent is typing">
                      <span />
                      <span />
                      <span />
                    </span>
                  ) : null}
                </article>
              ))}

              {confirmation ? (
                <div className="confirmation-card" data-testid="confirmation-card">
                  <div className="confirmation-head">
                    <p className="eyebrow">
                      {confirmation.kind === "ticket"
                        ? "Ticket approval"
                        : "Refund approval"}
                    </p>
                    {confirmation.expires_at ? (
                      <span className="confirmation-expiry">
                        Expires{" "}
                        {new Date(confirmation.expires_at).toLocaleTimeString(
                          [],
                          { hour: "2-digit", minute: "2-digit" },
                        )}
                      </span>
                    ) : null}
                  </div>
                  <p className="confirmation-title">{confirmation.title}</p>
                  {confirmation.amount ? (
                    <p className="confirmation-detail">
                      {confirmation.order_number
                        ? `Order ${confirmation.order_number} · `
                        : ""}
                      <strong>${confirmation.amount}</strong>
                    </p>
                  ) : confirmation.order_number ? (
                    <p className="confirmation-detail">
                      Order {confirmation.order_number}
                    </p>
                  ) : null}
                  <p className="confirmation-copy">
                    Nothing is created until you choose. This request expires
                    shortly.
                  </p>
                  <div className="confirmation-actions">
                    <button
                      className="primary-button"
                      type="button"
                      data-testid="confirm-approve"
                      disabled={deciding || streaming}
                      onClick={() => void decide("approve")}
                    >
                      {deciding ? "Working…" : "Approve"}
                    </button>
                    <button
                      className="secondary-button"
                      type="button"
                      data-testid="confirm-decline"
                      disabled={deciding || streaming}
                      onClick={() => void decide("decline")}
                    >
                      Decline
                    </button>
                  </div>
                </div>
              ) : null}

              {handoff ? (
                <div className="banner banner-handoff" data-testid="handoff-banner">
                  <strong>Handed to a teammate.</strong> {handoff}
                </div>
              ) : null}
              <div ref={endRef} />
            </div>

            {suggestions.length > 0 && messages.length === 0 ? (
              <div className="suggestions">
                {suggestions.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="suggestion"
                    onClick={() => void send(prompt)}
                    disabled={streaming}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            ) : null}

            <form className="composer" onSubmit={onSubmit}>
              <label className="sr-only" htmlFor="message">
                Message
              </label>
              <textarea
                id="message"
                data-testid="composer"
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void send(input);
                  }
                }}
                placeholder={
                  confirmation
                    ? "Approve or decline the request above…"
                    : streaming
                      ? "The agent is replying…"
                      : "Ask about an order, a refund or talk to a person…"
                }
                maxLength={2000}
                rows={2}
                disabled={streaming || Boolean(confirmation)}
              />
              <div className="composer-foot">
                <span className="hint">
                  Enter to send · Shift + Enter for a new line
                </span>
                <button
                  className="primary-button"
                  type="submit"
                  data-testid="send-button"
                  disabled={
                    streaming || Boolean(confirmation) || !input.trim()
                  }
                >
                  Send
                </button>
              </div>
            </form>
          </section>
        )}
      </main>

      {activeCitation ? (
        <div
          className="drawer-backdrop"
          data-testid="citation-drawer"
          onClick={closeCitation}
        >
          <aside
            className="citation-drawer"
            role="dialog"
            aria-modal="true"
            aria-labelledby="citation-drawer-title"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="citation-drawer-head">
              <p className="eyebrow">Source [{activeCitation.n}]</p>
              <button
                className="drawer-close"
                type="button"
                data-testid="citation-drawer-close"
                aria-label="Close source"
                ref={drawerCloseRef}
                onClick={closeCitation}
              >
                ×
              </button>
            </div>
            <h2 id="citation-drawer-title">
              {chunk?.title ?? activeCitation.title}
            </h2>
            <p className="citation-path">
              {chunk?.heading_path ?? activeCitation.heading_path}
            </p>
            {chunkLoading ? (
              <p className="citation-loading" aria-live="polite">
                Loading source…
              </p>
            ) : null}
            {chunkError ? (
              <div className="banner banner-error">{chunkError}</div>
            ) : null}
            {chunk ? (
              <>
                <p className="citation-text">{chunk.text}</p>
                <p className="citation-meta">
                  {chunk.source_path} · version {chunk.doc_version}
                </p>
              </>
            ) : null}
          </aside>
        </div>
      ) : null}
    </div>
  );
}
