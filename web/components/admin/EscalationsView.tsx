"use client";

import { useCallback, useEffect, useState } from "react";
import type { FormEvent } from "react";

import { StatusBadge } from "@/components/shared/StatusBadge";
import {
  ApiError,
  claimEscalation,
  fetchAdminConversationMessages,
  fetchEscalations,
  replyToEscalation,
  resolveEscalation,
} from "@/lib/api";
import type { AdminIdentity, AdminMessage, Escalation } from "@/lib/api";
import { formatDate, humanLabel } from "@/lib/format";

import styles from "./Admin.module.css";

export type QueueFilter = "open" | "claimed" | "resolved" | "all";
const FILTERS: QueueFilter[] = ["open", "claimed", "resolved", "all"];

interface EscalationsViewProps {
  token: string;
  admin: AdminIdentity;
  onUnauthorized: () => void;
  onInspectRun: (runId: string) => void;
  onOpenCountChange?: (count: number) => void;
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return "Something went wrong. Please try again.";
}

export function EscalationsView({
  token,
  admin,
  onUnauthorized,
  onInspectRun,
  onOpenCountChange,
}: EscalationsViewProps) {
  const [queue, setQueue] = useState<Escalation[]>([]);
  const [filter, setFilter] = useState<QueueFilter>("open");
  const [selectedRecord, setSelectedRecord] = useState<Escalation | null>(null);
  const [transcript, setTranscript] = useState<AdminMessage[] | null>(null);
  const [transcriptNote, setTranscriptNote] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [reply, setReply] = useState("");
  const [resolutionNote, setResolutionNote] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadQueue = useCallback(
    async (activeFilter: QueueFilter) => {
      setLoading(true);
      try {
        const items = await fetchEscalations(token, activeFilter);
        setQueue(items);
        if (activeFilter === "open" && onOpenCountChange) {
          onOpenCountChange(items.length);
        }
        setSelectedRecord((prev) => {
          if (!prev) return null;
          return items.find((item) => item.id === prev.id) ?? prev;
        });
        setError(null);
      } catch (cause) {
        if (cause instanceof ApiError && cause.status === 401) {
          onUnauthorized();
        } else {
          setError(messageOf(cause));
        }
      } finally {
        setLoading(false);
      }
    },
    [token, onUnauthorized, onOpenCountChange],
  );

  useEffect(() => {
    const init = window.setTimeout(() => void loadQueue(filter), 0);
    const timer = window.setInterval(() => void loadQueue(filter), 15_000);
    return () => {
      window.clearTimeout(init);
      window.clearInterval(timer);
    };
  }, [filter, loadQueue]);

  const loadTranscript = useCallback(
    async (conversationId: string) => {
      setTranscript(null);
      setTranscriptNote(null);
      try {
        const items = await fetchAdminConversationMessages(token, conversationId);
        setTranscript(items);
      } catch (cause) {
        if (cause instanceof ApiError && cause.status === 404) {
          setTranscriptNote("Full transcript unavailable — showing handoff summary above.");
        } else if (cause instanceof ApiError && cause.status === 401) {
          onUnauthorized();
        } else {
          setTranscriptNote(messageOf(cause));
        }
      }
    },
    [token, onUnauthorized],
  );

  const selectedId = selectedRecord?.id ?? null;
  const selectedConversationId = selectedRecord?.conversation_id ?? null;

  useEffect(() => {
    if (!selectedConversationId) {
      return;
    }
    const init = window.setTimeout(() => void loadTranscript(selectedConversationId), 0);
    return () => window.clearTimeout(init);
  }, [selectedConversationId, loadTranscript]);

  function selectItem(item: Escalation) {
    setSelectedRecord(item);
    setTranscript(null);
    setTranscriptNote(null);
    setReply("");
    setResolutionNote("");
    setError(null);
    setNotice(null);
  }

  const canWrite = admin.role === "admin";
  const ownsClaim = Boolean(
    selectedRecord &&
      selectedRecord.status === "claimed" &&
      selectedRecord.assigned_admin === admin.id,
  );

  async function claimSelected() {
    if (!selectedRecord || !canWrite) return;
    setBusy(selectedRecord.id);
    setError(null);
    try {
      const updated = await claimEscalation(token, selectedRecord.id);
      setSelectedRecord(updated);
      setQueue((items) => items.map((item) => (item.id === updated.id ? updated : item)));
      setNotice("Escalation claimed. You can now reply and resolve it.");
      void loadQueue(filter);
    } catch (cause) {
      await loadQueue(filter);
      setError(messageOf(cause));
    } finally {
      setBusy(null);
    }
  }

  async function submitReply(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedRecord || !ownsClaim || !reply.trim()) return;
    setBusy("reply");
    setError(null);
    try {
      await replyToEscalation(token, selectedRecord.id, reply.trim());
      setReply("");
      setNotice("Reply sent to the customer.");
      await loadTranscript(selectedRecord.conversation_id);
    } catch (cause) {
      setError(messageOf(cause));
    } finally {
      setBusy(null);
    }
  }

  async function submitResolution(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedRecord || !ownsClaim || !resolutionNote.trim()) return;
    setBusy("resolve");
    setError(null);
    try {
      const updated = await resolveEscalation(
        token,
        selectedRecord.id,
        resolutionNote.trim(),
      );
      setSelectedRecord(updated);
      setQueue((items) => items.map((item) => (item.id === updated.id ? updated : item)));
      setResolutionNote("");
      setNotice("Escalation resolved and the conversation reopened.");
      void loadQueue(filter);
    } catch (cause) {
      setError(messageOf(cause));
    } finally {
      setBusy(null);
    }
  }

  return (
    <>
      <section className={styles.headingRow}>
        <div>
          <p className="eyebrow">Human support</p>
          <h1>Escalation queue</h1>
          <p className={styles.intro}>
            Review handoff summaries, inspect the run waterfall, claim a case, and keep the customer updated.
          </p>
        </div>
        <button
          className="btn-secondary"
          type="button"
          onClick={() => void loadQueue(filter)}
          disabled={loading}
        >
          {loading ? "Refreshing…" : "Refresh queue"}
        </button>
      </section>

      {error ? (
        <div className="banner banner-error" role="alert">
          {error}
        </div>
      ) : null}
      {notice ? (
        <div className="banner" role="status">
          {notice}
        </div>
      ) : null}

      <section
        className={`${styles.workspace}${selectedRecord ? ` ${styles.workspaceHasSelection}` : ""}`}
        aria-label="Escalation workspace"
      >
        <div className={styles.masterPanel}>
          <div className={styles.filterRow} role="tablist" aria-label="Filter escalations">
            {FILTERS.map((item) => (
              <button
                key={item}
                type="button"
                role="tab"
                aria-selected={filter === item}
                className={`${styles.filterBtn}${filter === item ? ` ${styles.filterBtnActive}` : ""}`}
                onClick={() => setFilter(item)}
              >
                {humanLabel(item)}
                {filter === item ? <span>{queue.length}</span> : null}
              </button>
            ))}
          </div>

          {loading && queue.length === 0 ? (
            <div className={styles.empty} aria-busy="true">
              Loading escalations…
            </div>
          ) : queue.length === 0 ? (
            <div className={styles.empty}>
              <strong>{filter === "open" ? "All caught up" : "No escalations here"}</strong>
              <span>
                {filter === "open"
                  ? "New customer handoffs will appear here."
                  : "Try another queue filter."}
              </span>
            </div>
          ) : (
            <div className={styles.masterList}>
              {queue.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  data-testid={`escalation-queue-item-${item.id}`}
                  className={`${styles.queueItem}${selectedId === item.id ? ` ${styles.queueItemSelected}` : ""}`}
                  onClick={() => selectItem(item)}
                >
                  <div className={styles.queueItemTop}>
                    <StatusBadge status={item.status} />
                    <span className={styles.queueMeta}>{formatDate(item.created_at)}</span>
                  </div>
                  <strong className={styles.queueItemTitle}>
                    {humanLabel(item.reason_code)}
                  </strong>
                  <span className={styles.queueSummary}>
                    {item.summary.split("\n")[0] || "Customer handoff"}
                  </span>
                </button>
              ))}
            </div>
          )}
          <p className={styles.queueFoot}>
            Showing up to 100 matching cases · refreshes every 15 seconds
          </p>
        </div>

        <section className={styles.detailPanel} aria-label="Selected escalation">
          {!selectedRecord ? (
            <div className={styles.empty} style={{ flex: 1 }}>
              <strong>Select an escalation</strong>
              <span>Handoff context and available actions will appear here.</span>
            </div>
          ) : (
            <>
              <button
                type="button"
                className={`btn-secondary ${styles.mobileBackBtn}`}
                onClick={() => setSelectedRecord(null)}
              >
                ← Back to queue
              </button>

              <div className={styles.detailHead}>
                <div>
                  <p className="eyebrow">Case · {selectedRecord.id.slice(0, 8)}</p>
                  <h2>{humanLabel(selectedRecord.reason_code)}</h2>
                </div>
                <div className={styles.detailHeadActions}>
                  <StatusBadge status={selectedRecord.status} />
                  {selectedRecord.run_id ? (
                    <button
                      type="button"
                      className="btn-secondary"
                      data-testid="escalation-inspect-run"
                      onClick={() => onInspectRun(selectedRecord.run_id!)}
                    >
                      Inspect Run →
                    </button>
                  ) : null}
                </div>
              </div>

              <div className={styles.detailMeta}>
                <span>
                  Created <strong>{formatDate(selectedRecord.created_at)}</strong>
                </span>
                <span>
                  Conversation{" "}
                  <strong className={styles.monoTag}>
                    {selectedRecord.conversation_id.slice(0, 8)}
                  </strong>
                </span>
                {selectedRecord.claimed_at ? (
                  <span>
                    Claimed <strong>{formatDate(selectedRecord.claimed_at)}</strong>
                  </span>
                ) : null}
                {selectedRecord.resolved_at ? (
                  <span>
                    Resolved <strong>{formatDate(selectedRecord.resolved_at)}</strong>
                  </span>
                ) : null}
              </div>

              <div className={styles.summaryCard}>
                <p className="eyebrow">Handoff summary</p>
                <pre>{selectedRecord.summary}</pre>
              </div>

              <div className={styles.summaryCard} data-testid="escalation-transcript">
                <p className="eyebrow">Conversation transcript (masked)</p>
                {transcriptNote ? (
                  <p className={styles.intro}>{transcriptNote}</p>
                ) : transcript === null ? (
                  <p className={styles.intro}>Loading conversation…</p>
                ) : transcript.length === 0 ? (
                  <p className={styles.intro}>No messages recorded yet.</p>
                ) : (
                  <div className={styles.transcriptList}>
                    {transcript.map((msg) => (
                      <div
                        key={msg.id}
                        className={`${styles.transcriptMsg}${
                          msg.role === "human_agent" ? ` ${styles.transcriptMsgTeammate}` : ""
                        }`}
                      >
                        <div className={styles.transcriptMsgHead}>
                          <strong>{humanLabel(msg.role)}</strong>
                          <span>
                            {msg.run_id ? (
                              <button
                                type="button"
                                className="btn-secondary"
                                style={{ minHeight: 28, padding: "2px 8px", fontSize: 12 }}
                                onClick={() => onInspectRun(msg.run_id!)}
                              >
                                Run {msg.run_id.slice(0, 8)}
                              </button>
                            ) : null}{" "}
                            {formatDate(msg.created_at)}
                          </span>
                        </div>
                        <p>{msg.content}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {selectedRecord.status === "open" ? (
                <div className={styles.actionBlock}>
                  <p className={styles.intro}>This case is waiting for a teammate.</p>
                  <button
                    className="btn-primary"
                    type="button"
                    data-testid="escalation-claim"
                    onClick={() => void claimSelected()}
                    disabled={!canWrite || busy === selectedRecord.id}
                  >
                    {busy === selectedRecord.id
                      ? "Claiming…"
                      : canWrite
                        ? "Claim this case"
                        : "Read-only access"}
                  </button>
                </div>
              ) : null}

              {selectedRecord.status === "claimed" && !ownsClaim ? (
                <div className="banner">This case is assigned to another teammate.</div>
              ) : null}

              {ownsClaim ? (
                <>
                  <form className={`${styles.actionBlock} ${styles.form}`} onSubmit={submitReply}>
                    <label htmlFor="admin-reply">Reply to customer</label>
                    <textarea
                      id="admin-reply"
                      data-testid="escalation-reply-input"
                      rows={4}
                      maxLength={2000}
                      required
                      value={reply}
                      onChange={(event) => setReply(event.target.value)}
                      placeholder="Write a clear, helpful reply…"
                    />
                    <div className={styles.formFoot}>
                      <small>{reply.length}/2000</small>
                      <button
                        className="btn-primary"
                        type="submit"
                        data-testid="escalation-reply-submit"
                        disabled={busy === "reply" || !reply.trim()}
                      >
                        {busy === "reply" ? "Sending…" : "Send reply"}
                      </button>
                    </div>
                  </form>
                  <form
                    className={`${styles.actionBlock} ${styles.form} ${styles.resolveForm}`}
                    onSubmit={submitResolution}
                  >
                    <label htmlFor="admin-resolution">Resolution note</label>
                    <textarea
                      id="admin-resolution"
                      data-testid="escalation-resolve-input"
                      rows={2}
                      maxLength={1000}
                      required
                      value={resolutionNote}
                      onChange={(event) => setResolutionNote(event.target.value)}
                      placeholder="Summarize how this was resolved…"
                    />
                    <div className={styles.formFoot}>
                      <small>{resolutionNote.length}/1000</small>
                      <button
                        className="btn-sage"
                        type="submit"
                        data-testid="escalation-resolve-submit"
                        disabled={busy === "resolve" || !resolutionNote.trim()}
                      >
                        {busy === "resolve" ? "Resolving…" : "Resolve case"}
                      </button>
                    </div>
                  </form>
                </>
              ) : null}

              {selectedRecord.status === "resolved" && selectedRecord.resolution_note ? (
                <div className={styles.summaryCard}>
                  <p className="eyebrow">Resolution note</p>
                  <p style={{ margin: "8px 0 0", fontSize: 14 }}>
                    {selectedRecord.resolution_note}
                  </p>
                </div>
              ) : null}
            </>
          )}
        </section>
      </section>
    </>
  );
}
