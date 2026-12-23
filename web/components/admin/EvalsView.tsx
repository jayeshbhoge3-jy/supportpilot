"use client";

import { useCallback, useEffect, useState } from "react";

import { StatusBadge } from "@/components/shared/StatusBadge";
import { ApiError, fetchEvalRunDetail, fetchEvalRuns } from "@/lib/api";
import type { EvalRunDetail, EvalRunSummary } from "@/lib/api";
import { formatDate, formatScore } from "@/lib/format";

import styles from "./Admin.module.css";

interface EvalsViewProps {
  token: string;
  onUnauthorized: () => void;
}

export function EvalsView({ token, onUnauthorized }: EvalsViewProps) {
  const [runs, setRuns] = useState<EvalRunSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [detail, setDetail] = useState<EvalRunDetail | null>(null);
  const [onlyFailed, setOnlyFailed] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadRuns = useCallback(async () => {
    setLoading(true);
    try {
      const items = await fetchEvalRuns(token);
      setRuns(items);
      if (items.length > 0) {
        setSelectedId((prev) => prev || items[0].id);
      }
      setError(null);
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) {
        onUnauthorized();
      } else if (cause instanceof ApiError && cause.status === 404) {
        setRuns([]);
      } else {
        setError(cause instanceof Error ? cause.message : "Could not load eval runs.");
      }
    } finally {
      setLoading(false);
    }
  }, [token, onUnauthorized]);

  useEffect(() => {
    const init = window.setTimeout(() => void loadRuns(), 0);
    return () => window.clearTimeout(init);
  }, [loadRuns]);

  useEffect(() => {
    if (!selectedId) {
      return;
    }
    fetchEvalRunDetail(token, selectedId)
      .then((res) => setDetail(res))
      .catch(() => setDetail(null));
  }, [token, selectedId]);

  function exportJson() {
    if (!detail) return;
    const blob = new Blob([JSON.stringify(detail, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `supportpilot-eval-${detail.suite}-${detail.id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const results = (detail?.results ?? []).filter((row) => (!onlyFailed ? true : !row.passed));
  const summary = (detail?.summary ?? {}) as Record<string, unknown>;
  const layerB = (summary.layer_b ?? {}) as Record<string, unknown>;
  const ragas = (summary.ragas ?? {}) as Record<string, unknown>;
  const passRate =
    typeof layerB.pass_rate === "number"
      ? layerB.pass_rate
      : typeof summary.pass_rate === "number"
        ? summary.pass_rate
        : null;
  const faithfulness =
    typeof ragas.faithfulness === "number"
      ? ragas.faithfulness
      : typeof summary.faithfulness === "number"
        ? summary.faithfulness
        : null;
  const toolAccuracy =
    typeof layerB.tool_call_accuracy === "number"
      ? layerB.tool_call_accuracy
      : typeof summary.tool_accuracy === "number"
        ? summary.tool_accuracy
        : null;

  return (
    <>
      <section className={styles.headingRow}>
        <div>
          <p className="eyebrow">Quality gates</p>
          <h1>Evaluation dashboard</h1>
          <p className={styles.intro}>
            Golden dataset regression runs, RAGAS retrieval grounding, and OWASP adversarial pass rates.
          </p>
        </div>
        <div className={styles.detailHeadActions}>
          <button
            type="button"
            className="btn-secondary"
            data-testid="evals-export"
            disabled={!detail}
            onClick={exportJson}
          >
            Export JSON
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => void loadRuns()}
            disabled={loading}
          >
            {loading ? "Refreshing…" : "Refresh"}
          </button>
        </div>
      </section>

      {error ? (
        <div className="banner banner-error" role="alert">
          {error}
        </div>
      ) : null}

      {runs.length === 0 ? (
        <div className={styles.panelCard}>
          <div className={styles.empty}>
            <strong>No evaluation runs recorded</strong>
            <span>
              Run the evaluation harness to populate golden, RAGAS, and adversarial metrics.
            </span>
          </div>
        </div>
      ) : (
        <div className={styles.panelCard} data-testid="evals-summary">
          <div className={styles.runsFiltersBar} style={{ padding: 0, border: 0 }}>
            <div className={styles.filterField}>
              <label htmlFor="eval-run-select">Eval run</label>
              <select
                id="eval-run-select"
                value={selectedId}
                onChange={(event) => setSelectedId(event.target.value)}
              >
                {runs.map((run) => (
                  <option key={run.id} value={run.id}>
                    {run.suite} · {run.dataset_version} · {run.git_sha.slice(0, 7)} ({formatDate(run.started_at)})
                  </option>
                ))}
              </select>
            </div>
            <div className={styles.filterField}>
              <label htmlFor="eval-filter">Show cases</label>
              <select
                id="eval-filter"
                value={onlyFailed ? "failed" : "all"}
                onChange={(event) => setOnlyFailed(event.target.value === "failed")}
              >
                <option value="all">All results</option>
                <option value="failed">Failed only</option>
              </select>
            </div>
          </div>

          <div className={styles.kpiGrid}>
            <div className={styles.kpiCard}>
              <p className="eyebrow">Suite status</p>
              <p className={styles.kpiValue}>{detail?.status ?? "—"}</p>
              <p className={styles.kpiSub}>{detail?.dataset_version ?? "—"}</p>
            </div>
            <div className={styles.kpiCard}>
              <p className="eyebrow">Pass rate</p>
              <p className={styles.kpiValue}>
                {passRate !== null ? `${(passRate * 100).toFixed(1)}%` : "—"}
              </p>
              <p className={styles.kpiSub}>golden cases</p>
            </div>
            <div className={styles.kpiCard}>
              <p className="eyebrow">Faithfulness</p>
              <p className={styles.kpiValue}>
                {faithfulness !== null ? faithfulness.toFixed(3) : "—"}
              </p>
              <p className={styles.kpiSub}>RAGAS grounding</p>
            </div>
            <div className={styles.kpiCard}>
              <p className="eyebrow">Tool accuracy</p>
              <p className={styles.kpiValue}>
                {toolAccuracy !== null ? `${(toolAccuracy * 100).toFixed(1)}%` : "—"}
              </p>
              <p className={styles.kpiSub}>deterministic layer B</p>
            </div>
          </div>

          <div className={styles.tableWrap}>
            <table className={styles.table} data-testid="evals-results-table">
              <thead>
                <tr>
                  <th>Case ID</th>
                  <th>Metric</th>
                  <th>Score</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {results.map((row, idx) => (
                  <tr key={`${row.case_id}-${row.metric}-${idx}`}>
                    <td className={styles.monoTag}>{row.case_id}</td>
                    <td>{row.metric}</td>
                    <td className={styles.monoTag}>{formatScore(row.score)}</td>
                    <td>
                      <StatusBadge status={row.passed ? "passed" : "failed"} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}
