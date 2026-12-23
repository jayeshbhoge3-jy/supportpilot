"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  ApiError,
  confirmWrite,
  createConversation,
  DEMO_MODE,
  demoLogin,
  fetchHealth,
  fetchPersonas,
  fetchReady,
  getConversation,
  getConversationUpdates,
  getKbChunk,
  listConversations,
  streamMessage,
} from "@/lib/api";
import type {
  ConversationDetail,
  ConversationListItem,
  Customer,
  KbChunk,
  Persona,
  SseEvent,
} from "@/lib/api";

import styles from "./Chat.module.css";
import { CitationDrawer } from "./CitationDrawer";
import { Composer } from "./Composer";
import { ConfirmationCard } from "./ConfirmationCard";
import type { ConfirmationState } from "./ConfirmationCard";
import { MessageBubble } from "./MessageBubble";
import type { ChatMessage, Citation, ToolChip } from "./MessageBubble";
import { PersonaPicker } from "./PersonaPicker";
import { Rail } from "./Rail";
import type { AgentHealth } from "./Rail";
import { RecruiterDrawer } from "./RecruiterDrawer";

interface Session {
  token: string;
  expiresAt: string;
  conversationId: string;
  customer: Customer;
  persona: Persona | null;
}

const CUSTOMER_SESSION_KEY = "supportpilot.customer.session";

function readSavedCustomerSession(): Session | null {
  if (typeof window === "undefined") return null;
  const raw = window.sessionStorage.getItem(CUSTOMER_SESSION_KEY);
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Session;
    if (!parsed?.token || !parsed?.expiresAt || !parsed?.conversationId || !parsed?.customer) {
      window.sessionStorage.removeItem(CUSTOMER_SESSION_KEY);
      return null;
    }
    if (new Date(parsed.expiresAt).getTime() <= Date.now()) {
      window.sessionStorage.removeItem(CUSTOMER_SESSION_KEY);
      return null;
    }
    return parsed;
  } catch {
    window.sessionStorage.removeItem(CUSTOMER_SESSION_KEY);
    return null;
  }
}

function saveCustomerSession(session: Session | null): void {
  if (typeof window === "undefined") return;
  if (!session) {
    window.sessionStorage.removeItem(CUSTOMER_SESSION_KEY);
  } else {
    window.sessionStorage.setItem(CUSTOMER_SESSION_KEY, JSON.stringify(session));
  }
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return "Something went wrong. Please try again.";
}

function mapDetailToMessages(detail: ConversationDetail): ChatMessage[] {
  return detail.messages
    .filter((msg) => msg.role === "user" || msg.role === "assistant" || msg.role === "human_agent")
    .map((msg) => ({
      id: msg.id,
      role: msg.role as ChatMessage["role"],
      content: msg.content,
      tools: [],
      citations: Array.isArray(msg.citations) ? msg.citations : [],
      streaming: false,
    }));
}

export default function Chat() {
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [personaError, setPersonaError] = useState<string | null>(null);
  const [loadingPersonas, setLoadingPersonas] = useState(true);
  const [selected, setSelected] = useState<Persona | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [conversations, setConversations] = useState<ConversationListItem[]>([]);
  const [conversationStatus, setConversationStatus] = useState<string>("open");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [starting, setStarting] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [handoff, setHandoff] = useState<string | null>(null);
  const [handoffSince, setHandoffSince] = useState<string | null>(null);
  const [resolvedNotice, setResolvedNotice] = useState<string | null>(null);
  const [confirmation, setConfirmation] = useState<ConfirmationState | null>(null);
  const [deciding, setDeciding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [retryCountdown, setRetryCountdown] = useState<number>(0);
  const [offlineFallback, setOfflineFallback] = useState(false);
  const [sessionExpired, setSessionExpired] = useState(false);
  const [lastFailedMessage, setLastFailedMessage] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [chunk, setChunk] = useState<KbChunk | null>(null);
  const [chunkError, setChunkError] = useState<string | null>(null);
  const [chunkLoading, setChunkLoading] = useState(false);
  const [health, setHealth] = useState<AgentHealth>("online");
  const [recruiterOpen, setRecruiterOpen] = useState(false);
  const [showJumpLatest, setShowJumpLatest] = useState(false);

  const counter = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const drawerAbortRef = useRef<AbortController | null>(null);
  const messagesScrollRef = useRef<HTMLDivElement | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const isNearBottomRef = useRef(true);

  const loadPersonas = useCallback((signal?: AbortSignal) => {
    setLoadingPersonas(true);
    setPersonaError(null);
    fetchPersonas(signal)
      .then((data) => {
        setPersonas(data);
        setLoadingPersonas(false);
      })
      .catch((cause: unknown) => {
        if (signal?.aborted) return;
        setPersonaError(messageOf(cause));
        setLoadingPersonas(false);
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => loadPersonas(controller.signal), 0);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [loadPersonas]);

  useEffect(() => {
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      if (params.get("mode") === "recruiter") {
        window.setTimeout(() => setRecruiterOpen(true), 0);
      }
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function checkHealth() {
      try {
        await fetchHealth();
        try {
          const ready = await fetchReady();
          if (!cancelled) {
            setHealth(ready.status === "ready" || ready.status === "ok" ? "online" : "degraded");
          }
        } catch {
          if (!cancelled) setHealth("degraded");
        }
      } catch {
        if (!cancelled) setHealth("offline");
      }
    }
    void checkHealth();
    const timer = window.setInterval(() => void checkHealth(), 30_000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (retryCountdown <= 0) return;
    const timer = window.setTimeout(() => {
      setRetryCountdown((prev) => Math.max(0, prev - 1));
    }, 1000);
    return () => window.clearTimeout(timer);
  }, [retryCountdown]);

  const hydrateConversation = useCallback(
    async (activeSession: Session, conversationId: string) => {
      const [listRes, detail] = await Promise.all([
        listConversations(activeSession.token),
        getConversation(activeSession.token, conversationId),
      ]);
      setConversations(listRes.items);
      setConversationStatus(detail.status);
      setMessages(mapDetailToMessages(detail));
      setResolvedNotice(null);
      if (detail.status === "escalated") {
        setHandoff("A teammate will pick this up. They can see the conversation.");
        setHandoffSince(detail.updated_at);
      } else {
        setHandoff(null);
        setHandoffSince(null);
      }
      if (detail.pending_confirmation) {
        const p = detail.pending_confirmation;
        setConfirmation({
          confirmation_id: p.id,
          kind: p.kind,
          title: p.title,
          order_number: p.order_number ?? undefined,
          amount: p.amount ?? undefined,
          expires_at: p.expires_at,
          assistantId: detail.messages.at(-1)?.id ?? "assistant-hydrated",
          idempotencyKey: crypto.randomUUID(),
        });
      } else {
        setConfirmation(null);
      }
    },
    [],
  );

  // Restore saved tab session on mount if valid; otherwise stay on landing picker.
  useEffect(() => {
    const saved = readSavedCustomerSession();
    if (!saved) return;
    let cancelled = false;
    window.setTimeout(() => {
      if (cancelled) return;
      setSession(saved);
      setSelected(saved.persona);
      void hydrateConversation(saved, saved.conversationId).catch((cause: unknown) => {
        if (cancelled) return;
        if (cause instanceof ApiError && cause.status === 401) {
          saveCustomerSession(null);
          setSession(null);
        }
      });
    }, 0);
    return () => {
      cancelled = true;
    };
  }, [hydrateConversation]);

  // BF-04: auto-scroll only when near bottom; instant during streaming so smooth scroll doesn't fight.
  useEffect(() => {
    if (isNearBottomRef.current) {
      endRef.current?.scrollIntoView({
        behavior: streaming ? "auto" : "smooth",
        block: "end",
      });
    }
  }, [messages, handoff, confirmation, streaming]);

  function handleMessagesScroll() {
    const el = messagesScrollRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    const near = distance < 80;
    isNearBottomRef.current = near;
    setShowJumpLatest(!near && messages.length > 0);
  }

  function jumpToLatest() {
    isNearBottomRef.current = true;
    setShowJumpLatest(false);
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }

  // BF-03: poll for human-agent replies whenever conversationStatus === "escalated".
  useEffect(() => {
    if (conversationStatus !== "escalated" || !session) {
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
        if (cancelled) return;
        cursor = updates.next_since;
        const incoming = updates.messages.filter(
          (message) => message.role === "human_agent",
        );
        if (incoming.length > 0) {
          setMessages((previous) => {
            const existing = new Set(previous.map((message) => message.id));
            const additions: ChatMessage[] = incoming
              .filter((message) => !existing.has(`agent-${message.id}`) && !existing.has(message.id))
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
        if (updates.status !== "escalated") {
          setConversationStatus(updates.status);
          setHandoff(null);
          setResolvedNotice(
            "Teammate marked this conversation resolved — you can continue chatting with SupportPilot.",
          );
          return;
        }
      } catch (cause: unknown) {
        if (cause instanceof ApiError && cause.status === 401) {
          setSessionExpired(true);
          setError("Your demo session expired. Refresh your session to continue.");
          return;
        }
      } finally {
        if (!cancelled && conversationStatus === "escalated") {
          timer = setTimeout(() => void poll(), 5_000);
        }
      }
    }

    timer = setTimeout(() => void poll(), 5_000);
    return () => {
      cancelled = true;
      controller.abort();
      if (timer) clearTimeout(timer);
    };
  }, [conversationStatus, handoffSince, session]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      drawerAbortRef.current?.abort();
    };
  }, []);

  function nextId(prefix: string): string {
    counter.current += 1;
    return `${prefix}-${counter.current}`;
  }

  const fetchCitationChunk = useCallback(
    (citation: Citation) => {
      if (!session) return;
      drawerAbortRef.current?.abort();
      const controller = new AbortController();
      drawerAbortRef.current = controller;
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
    },
    [session],
  );

  function openCitation(citation: Citation) {
    setActiveCitation(citation);
    fetchCitationChunk(citation);
  }

  const closeCitation = useCallback(() => {
    drawerAbortRef.current?.abort();
    drawerAbortRef.current = null;
    setActiveCitation(null);
  }, []);

  async function startChat(persona: Persona): Promise<Session | null> {
    if (starting) return null;
    setStarting(true);
    setError(null);
    setOfflineFallback(false);
    setSessionExpired(false);
    setRetryCountdown(0);
    setHandoff(null);
    setHandoffSince(null);
    setResolvedNotice(null);
    setConversationStatus("open");
    try {
      const login = await demoLogin(persona.persona_id);
      const conversationId = await createConversation(login.access_token);
      const nextSession: Session = {
        token: login.access_token,
        expiresAt: login.expires_at,
        conversationId,
        customer: login.customer,
        persona,
      };
      setSession(nextSession);
      saveCustomerSession(nextSession);
      setSelected(persona);
      setMessages([]);
      setInput("");
      setConfirmation(null);
      closeCitation();
      try {
        const listRes = await listConversations(login.access_token);
        setConversations(listRes.items);
      } catch {
        setConversations([]);
      }
      return nextSession;
    } catch (cause) {
      setError(messageOf(cause));
      return null;
    } finally {
      setStarting(false);
    }
  }

  async function selectConversation(conversationId: string) {
    if (!session || streaming || deciding) return;
    setError(null);
    try {
      const updatedSession = { ...session, conversationId };
      setSession(updatedSession);
      saveCustomerSession(updatedSession);
      await hydrateConversation(updatedSession, conversationId);
    } catch (cause: unknown) {
      if (cause instanceof ApiError && cause.status === 401) {
        setSessionExpired(true);
      }
      setError(messageOf(cause));
    }
  }

  async function refreshExpiredSession() {
    if (!selected) {
      resetToPicker();
      return;
    }
    try {
      const login = await demoLogin(selected.persona_id);
      const activeId = session?.conversationId ?? (await createConversation(login.access_token));
      const refreshed: Session = {
        token: login.access_token,
        expiresAt: login.expires_at,
        conversationId: activeId,
        customer: login.customer,
        persona: selected,
      };
      setSession(refreshed);
      saveCustomerSession(refreshed);
      setSessionExpired(false);
      setError(null);
      await hydrateConversation(refreshed, activeId);
    } catch (cause) {
      setError(messageOf(cause));
    }
  }

  function handleEvent(event: SseEvent, assistantId: string) {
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
          if (message.id !== assistantId) return message;
          const index = message.tools.findLastIndex(
            (tool) => tool.name === name && tool.ok === null,
          );
          if (index < 0) return message;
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
        idempotencyKey: crypto.randomUUID(),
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
      setConversationStatus("escalated");
      setResolvedNotice(null);
      setHandoff(
        event.data.message ??
          "A teammate will pick this up. They can see the conversation.",
      );
      setHandoffSince(event.data.created_at ?? new Date().toISOString());
    } else if (event.event === "error") {
      const code = event.data.code ?? "";
      if (code === "demo_budget" || code === "provider_outage") {
        setOfflineFallback(true);
      }
      setError("The agent hit a problem finishing that turn. Please try again.");
      setMessages((previous) =>
        previous.map((message) =>
          message.id === assistantId && !message.content
            ? { ...message, content: "I couldn't complete that. Please try again." }
            : message,
        ),
      );
    }
  }

  async function sendWithSession(activeSession: Session, text: string) {
    const trimmed = text.trim();
    if (!trimmed || streaming) return;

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

    isNearBottomRef.current = true;
    setMessages((previous) => [...previous, userMessage, assistantMessage]);
    setInput("");
    setError(null);
    setOfflineFallback(false);
    setSessionExpired(false);
    setRetryCountdown(0);
    setLastFailedMessage(null);
    setResolvedNotice(null);
    setConfirmation(null);
    closeCitation();
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const events = await streamMessage(
        activeSession.token,
        activeSession.conversationId,
        trimmed,
        controller.signal,
      );
      for await (const event of events) {
        handleEvent(event, assistantId);
      }
      try {
        const listRes = await listConversations(activeSession.token);
        setConversations(listRes.items);
      } catch {
        // Non-critical sidebar refresh.
      }
    } catch (cause) {
      if (!controller.signal.aborted) {
        setLastFailedMessage(trimmed);
        if (cause instanceof ApiError) {
          if (cause.status === 401) setSessionExpired(true);
          if (cause.status === 429) {
            if (cause.typeSlug === "demo-budget") {
              setOfflineFallback(true);
            } else {
              setRetryCountdown(cause.retryAfterSeconds ?? 15);
            }
          }
          if (cause.status === 503) setOfflineFallback(true);
        }
        setError(messageOf(cause));
        setMessages((previous) =>
          previous.map((message) =>
            message.id === assistantId && !message.content
              ? { ...message, content: "I couldn't complete that. Please try again." }
              : message,
          ),
        );
      }
    } finally {
      setStreaming(false);
      setMessages((previous) =>
        previous.map((message) =>
          message.id === assistantId ? { ...message, streaming: false } : message,
        ),
      );
      abortRef.current = null;
    }
  }

  async function send(text: string) {
    if (!session) return;
    await sendWithSession(session, text);
  }

  async function decide(decision: "approve" | "decline") {
    if (!session || !confirmation || deciding || streaming) return;
    const active = confirmation;
    setDeciding(true);
    setError(null);
    setMessages((previous) =>
      previous.map((message) =>
        message.id === active.assistantId ? { ...message, streaming: true } : message,
      ),
    );

    const controller = new AbortController();
    abortRef.current = controller;
    let shouldClearCard = false;
    try {
      const events = await confirmWrite(
        session.token,
        session.conversationId,
        active.confirmation_id,
        decision,
        active.idempotencyKey,
        controller.signal,
      );
      for await (const event of events) {
        handleEvent(event, active.assistantId);
      }
      shouldClearCard = true;
    } catch (cause) {
      if (!controller.signal.aborted) {
        setError(messageOf(cause));
        if (cause instanceof ApiError) {
          if (cause.status === 401) {
            setSessionExpired(true);
          } else if (
            cause.status === 404 ||
            (cause.status === 409 && cause.typeSlug === "confirmation-expired")
          ) {
            shouldClearCard = true;
          }
        }
      }
    } finally {
      setDeciding(false);
      if (shouldClearCard) {
        setConfirmation(null);
      }
      setMessages((previous) =>
        previous.map((message) =>
          message.id === active.assistantId ? { ...message, streaming: false } : message,
        ),
      );
      abortRef.current = null;
    }
  }

  function stopStreaming() {
    abortRef.current?.abort();
  }

  function resetToPicker() {
    abortRef.current?.abort();
    saveCustomerSession(null);
    setSession(null);
    setSelected(null);
    setConversations([]);
    setConversationStatus("open");
    setMessages([]);
    setHandoff(null);
    setHandoffSince(null);
    setResolvedNotice(null);
    setConfirmation(null);
    closeCitation();
    setDeciding(false);
    setError(null);
    setOfflineFallback(false);
    setSessionExpired(false);
    setRetryCountdown(0);
    setLastFailedMessage(null);
    setInput("");
    setStreaming(false);
  }

  async function runRecruiterScenario(personaId: string, prompt: string) {
    const target = personas.find((item) => item.persona_id === personaId);
    if (!target) return;
    const activeSession =
      session && selected?.persona_id === personaId
        ? session
        : await startChat(target);
    if (activeSession) {
      await sendWithSession(activeSession, prompt);
    }
  }

  const suggestions = selected?.example_prompts ?? [];

  return (
    <div className={`${styles.shell}${!session ? ` ${styles.shellPicker}` : ""}`}>
      <Rail
        health={health}
        demoMode={DEMO_MODE}
        customer={session?.customer ?? null}
        persona={selected}
        conversations={conversations}
        activeConversationId={session?.conversationId ?? null}
        busy={starting || streaming || deciding}
        isPicker={!session}
        onSelectConversation={(id) => void selectConversation(id)}
        onNewConversation={() => selected && void startChat(selected)}
        onChangeCustomer={resetToPicker}
        onOpenRecruiter={() => setRecruiterOpen(true)}
      />

      <main id="main-content" className={styles.console}>
        <header className={styles.consoleHead}>
          <div>
            <p className="eyebrow">Customer support</p>
            <h1>{session ? "How can we help?" : "Test the support agent"}</h1>
          </div>
          <div className={styles.headActions}>
            <span className={styles.pill}>LangGraph · SSE</span>
          </div>
        </header>

        {error ? (
          <div className="banner banner-error" data-testid="error-banner" role="alert">
            <span>
              {retryCountdown > 0
                ? `Too many messages right now — please wait ${retryCountdown}s before trying again.`
                : error}
            </span>
            <div className={styles.composerActions}>
              {sessionExpired ? (
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => void refreshExpiredSession()}
                >
                  Refresh session
                </button>
              ) : null}
              {offlineFallback && session ? (
                <button
                  type="button"
                  className="btn-sage"
                  onClick={() => void send("I want to talk to a person.")}
                >
                  Talk to a teammate
                </button>
              ) : null}
              {lastFailedMessage && !streaming && retryCountdown === 0 ? (
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => void send(lastFailedMessage)}
                >
                  Retry
                </button>
              ) : null}
            </div>
          </div>
        ) : null}

        {offlineFallback && !error ? (
          <div className="banner" role="status">
            <span>
              Live AI capacity is paused for this demo window. You can still browse
              policy citations or connect to a teammate.
            </span>
          </div>
        ) : null}

        {resolvedNotice ? (
          <div className="banner banner-info" role="status">
            <span>{resolvedNotice}</span>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setResolvedNotice(null)}
            >
              Dismiss
            </button>
          </div>
        ) : null}

        {!session ? (
          <PersonaPicker
            personas={personas}
            loading={loadingPersonas}
            error={personaError}
            selected={selected}
            starting={starting}
            onSelect={setSelected}
            onStart={(persona) => void startChat(persona)}
            onRetryPersonas={() => loadPersonas()}
          />
        ) : (
          <section className={styles.chat} aria-label="Support conversation">
            <div
              ref={messagesScrollRef}
              className={styles.messages}
              role="log"
              aria-live="polite"
              onScroll={handleMessagesScroll}
            >
              {messages.length === 0 ? (
                <div className={styles.empty}>
                  <p className={styles.emptyTitle}>
                    Ask {session.customer.display_name.split(" ")[0]} something.
                  </p>
                  <p className={styles.emptyCopy}>
                    Order numbers from the demo data work best. Try a suggestion
                    below.
                  </p>
                </div>
              ) : null}

              {messages.map((message) => (
                <MessageBubble
                  key={message.id}
                  message={message}
                  customerName={session.customer.display_name}
                  onOpenCitation={(citation) => openCitation(citation)}
                />
              ))}

              {confirmation ? (
                <ConfirmationCard
                  confirmation={confirmation}
                  deciding={deciding}
                  streaming={streaming}
                  onDecide={(decision) => void decide(decision)}
                  onDismissExpired={() => setConfirmation(null)}
                />
              ) : null}

              {handoff ? (
                <div className="banner banner-handoff" data-testid="handoff-banner">
                  <span>
                    <strong>Handed to a teammate.</strong> {handoff}
                  </span>
                </div>
              ) : null}
              <div ref={endRef} />
            </div>

            {showJumpLatest ? (
              <button
                type="button"
                className={styles.jumpLatest}
                data-testid="scroll-to-bottom"
                onClick={jumpToLatest}
              >
                Jump to latest ↓
              </button>
            ) : null}

            <Composer
              input={input}
              streaming={streaming}
              disabled={Boolean(confirmation) || conversationStatus === "closed"}
              placeholder={
                confirmation
                  ? "Approve or decline the request above…"
                  : streaming
                    ? "The agent is replying…"
                    : conversationStatus === "closed"
                      ? "This conversation is closed."
                      : "Ask about an order, a refund or talk to a person…"
              }
              suggestions={suggestions}
              hasMessages={messages.length > 0}
              onChange={setInput}
              onSend={(text) => void send(text)}
              onStop={stopStreaming}
            />
          </section>
        )}
      </main>

      <CitationDrawer
        citation={activeCitation}
        chunk={chunk}
        loading={chunkLoading}
        error={chunkError}
        onClose={closeCitation}
        onRetry={() => activeCitation && fetchCitationChunk(activeCitation)}
      />

      <RecruiterDrawer
        open={recruiterOpen}
        demoMode={DEMO_MODE}
        onClose={() => setRecruiterOpen(false)}
        onRunScenario={(personaId, prompt) => void runRecruiterScenario(personaId, prompt)}
      />
    </div>
  );
}
