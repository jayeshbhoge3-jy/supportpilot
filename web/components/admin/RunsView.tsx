"use client";

import { useCallback, useEffect, useState } from "react";
import type { FormEvent } from "react";

import { StatusBadge } from "@/components/shared/StatusBadge";
import { ApiError, fetchRunDetail, fetchRuns } from "@/lib/api";
import type { RunDetail, RunQueryParams, RunSummary } from "@/lib/api";
import { formatDate, formatDuration, formatUsd, humanLabel } from "@/lib/format";

import styles from "./Admin.module.css";
import { RunWaterfall } from "./RunWaterfall";

interface RunsViewProps {
  token: string;
  initialRunId?: string | null;
  onUnauthorized: () => void;
  onSelectRunUrl?: (runId: string | null) => void;
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return "Could not load runs.";
}

export function RunsView({
  token,
  initialRunId = null,
  onUnauthorized,
  onSelectRunUrl,
}: RunsViewProps) {
  const [statusFilter, setStatusFilter] = useState("");
  const [intentFilter, setIntentFilter] = useState("");
  const [escalatedFilter, setEscalatedFilter] = useState("");
  const [sinceFilter, setSinceFilter] = useState("");
  const [untilFilter, setUntilFilter] = useState("");

  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(initialRunId);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const buildParams = useCallback(
    (cursor?: string | null): RunQueryParams => ({
      status: statusFilter || undefined,
      intent: intentFilter || undefined,
      escalated: escalatedFilter || undefined,
      since: sinceFilter || undefined,
      until: untilFilter || undefined,
      limit: 50,
      cursor: cursor ?? undefined,
    }),
    [statusFilter, intentFilter, escalatedFilter, sinceFilter, untilFilter],
  );

  const loadRuns = useCallback(
    async (params: RunQueryParams, append = false) => {
      if (append) {
        setLoadingMore(true);
      } else {
        setLoading(true);
      }
      try {
        const res = await fetchRuns(token, params);
        setRuns((prev) => (append ? [...prev, ...res.items] : res.items));
        setNextCursor(res.next_cursor);
        setError(null);
      } catch (cause) {
        if (cause instanceof ApiError && cause.status === 401) {
          onUnauthorized();
        } else {
          setError(messageOf(cause));
        }
      } finally {
        setLoading(false);
        setLoadingMore(false);
      }
    },
    [token, onUnauthorized],
  );

  const loadDetail = useCallback(
    async (runId: string) => {
      setLoadingDetail(true);
      try {
        const res = await fetchRunDetail(token, runId);
        setDetail(res);
        setError(null);
      } catch (cause) {
        if (cause instanceof ApiError && cause.status === 401) {
          onUnauthorized();
        } else {
          setError(messageOf(cause));
        }
      } finally {
        setLoadingDetail(false);
      }
    },
    [token, onUnauthorized],
  );

  useEffect(() => {
    const init = window.setTimeout(() => void loadRuns({ limit: 50 }), 0);
    return () => window.clearTimeout(init);
  }, [loadRuns]);

  useEffect(() => {
    if (initialRunId) {
      const sync = window.setTimeout(() => setSelectedRunId(initialRunId), 0);
      return () => window.clearTimeout(sync);
    }
    return undefined;
  }, [initialRunId]);

  useEffect(() => {
    if (!selectedRunId) {
      return;
    }
    const init = window.setTimeout(() => void loadDetail(selectedRunId), 0);
    return () => window.clearTimeout(init);
  }, [selectedRunId, loadDetail]);

  function applyFilters(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void loadRuns(buildParams(null), false);
  }

  function resetFilters() {
    setStatusFilter("");
    setIntentFilter("");
    setEscalatedFilter("");
    setSinceFilter("");
    setUntilFilter("");
    void loadRuns({ limit: 50 }, false);
  }

  function selectRun(runId: string | null) {
    setSelectedRunId(runId);
    if (!runId) setDetail(null);
    onSelectRunUrl?.(runId);
  }

  return (
    <>
      <section className={styles.headingRow}>
        <div>
          <p className="eyebrow">Observability</p>
          <h1>Agent runs &amp; waterfall</h1>
          <p className={styles.intro}>
            Inspect node durations, confidence gate scores, masked tool calls, and retrieved KB chunks from PostgreSQL.
          </p>
        </div>
        <button
          type="button"
          className="btn-secondary"
          onClick={() => void loadRuns(buildParams(null), false)}
          disabled={loading}
        >
          {loading ? "Refreshing…" : "Refresh runs"}
        </button>
      </section>

      <form
        className={styles.runsFiltersBar}
        data-testid="runs-filters"
        onSubmit={applyFilters}
      >
        <div className={styles.filterField}>
          <label htmlFor="runs-status">Status</label>
          <select
            id="runs-status"
            data-testid="runs-filter-status"
            value={statusFilter}
            onChange={(event) => setStatusFilter(event.target.value)}
          >
            <option value="">All statuses</option>
            <option value="completed">completed</option>
            <option value="escalated">escalated</option>
            <option value="failed">failed</option>
            <option value="blocked">blocked</option>
            <option value="running">running</option>
          </select>
        </div>

        <div className={styles.filterField}>
          <label htmlFor="runs-intent">Intent</label>
          <input
            id="runs-intent"
            data-testid="runs-filter-intent"
            type="text"
            maxLength={40}
            placeholder="e.g. policy_question"
            value={intentFilter}
            onChange={(event) => setIntentFilter(event.target.value)}
          />
        </div>

        <div className={styles.filterField}>
          <label htmlFor="runs-escalated">Escalated</label>
          <select
            id="runs-escalated"
            data-testid="runs-filter-escalated"
            value={escalatedFilter}
            onChange={(event) => setEscalatedFilter(event.target.value)}
          >
            <option value="">All</option>
            <option value="true">Escalated only</option>
            <option value="false">Not escalated</option>
          </select>
        </div>

        <div className={styles.filterField}>
          <label htmlFor="runs-since">Since</label>
          <input
            id="runs-since"
            type="datetime-local"
            value={sinceFilter}
            onChange={(event) => setSinceFilter(event.target.value)}
          />
        </div>

        <div className={styles.filterField}>
          <label htmlFor="runs-until">Until</label>
          <input
            id="runs-until"
            type="datetime-local"
            value={untilFilter}
            onChange={(event) => setUntilFilter(event.target.value)}
          />
        </div>

        <div className={styles.filterActions}>
          <button type="submit" className="btn-primary" disabled={loading}>
            Apply
          </button>
          <button type="button" className="btn-secondary" onClick={resetFilters}>
            Reset
          </button>
        </div>
      </form>

      {error ? (
        <div className="banner banner-error" role="alert">
          {error}
        </div>
      ) : null}

      <section
        className={`${styles.workspace}${selectedRunId ? ` ${styles.workspaceHasSelection}` : ""}`}
        aria-label="Agent runs workspace"
      >
        <div className={styles.masterPanel} data-testid="runs-list">
          {loading && runs.length === 0 ? (
            <div className={styles.empty} aria-busy="true">
              Loading runs…
            </div>
          ) : runs.length === 0 ? (
            <div className={styles.empty}>
              <strong>No runs match these filters</strong>
              <span>Adjust status, intent, or date range to see recorded agent runs.</span>
            </div>
          ) : (
            <div className={styles.masterList}>
              {runs.map((run) => (
                <button
                  key={run.id}
                  type="button"
                  data-testid={`run-row-${run.id}`}
                  className={`${styles.queueItem}${selectedRunId === run.id ? ` ${styles.queueItemSelected}` : ""}`}
                  onClick={() => selectRun(run.id)}
                >
                  <div className={styles.queueItemTop}>
                    <StatusBadge status={run.status} />
                    <span className={styles.queueMeta}>
                      {formatDuration(run.latency_ms)} · {formatUsd(run.cost_usd_shadow)}
                    </span>
                  </div>
                  <strong className={styles.queueItemTitle}>
                    {humanLabel(run.intent ?? "unclassified")}
                    {run.confidence !== null ? ` (${run.confidence.toFixed(2)})` : ""}
                  </strong>
                  <span className={styles.queueMeta}>
                    {run.prompt_tokens + run.completion_tokens} tok · {formatDate(run.started_at)}
                  </span>
                </button>
              ))}
              {nextCursor ? (
                <button
                  type="button"
                  className="btn-secondary"
                  data-testid="runs-load-more"
                  disabled={loadingMore}
                  onClick={() => void loadRuns(buildParams(nextCursor), true)}
                >
                  {loadingMore ? "Loading…" : "Load more runs"}
                </button>
              ) : null}
            </div>
          )}
        </div>

        <section className={styles.detailPanel} aria-label="Selected run detail">
          {!selectedRunId ? (
            <div className={styles.empty} style={{ flex: 1 }}>
              <strong>Select a run</strong>
              <span>
                Node durations, confidence scores, tool calls, and retrieved chunks will appear here.
              </span>
            </div>
          ) : loadingDetail ? (
            <div className={styles.empty} aria-busy="true">
              Loading run waterfall…
            </div>
          ) : detail ? (
            <RunWaterfall run={detail} onBack={() => selectRun(null)} />
          ) : (
            <div className={styles.empty}>
              <strong>Run not found</strong>
              <span>This run may have been pruned by retention.</span>
            </div>
          )}
        </section>
      </section>
    </>
  );
}
