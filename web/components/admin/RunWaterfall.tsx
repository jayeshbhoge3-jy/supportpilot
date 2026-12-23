"use client";

import { useState } from "react";

import { StatusBadge } from "@/components/shared/StatusBadge";
import type { RunDetail } from "@/lib/api";
import {
  formatDate,
  formatDuration,
  formatScore,
  formatUsd,
  humanLabel,
  sanitizeHttpUrl,
} from "@/lib/format";

import styles from "./Admin.module.css";

interface RunWaterfallProps {
  run: RunDetail;
  onBack?: () => void;
}

const LANGFUSE_HOST = sanitizeHttpUrl(process.env.NEXT_PUBLIC_LANGFUSE_HOST);

function barClassForNode(node: string): string {
  if (node === "sanitize" || node === "verify") return styles.stepBarGuard;
  if (node === "tool_agent" || node === "confirm" || node === "execute_write") {
    return styles.stepBarTool;
  }
  if (node === "respond") return styles.stepBarRespond;
  if (node === "escalate" || node === "refuse") return styles.stepBarEscalate;
  return "";
}

export function RunWaterfall({ run, onBack }: RunWaterfallProps) {
  const [expandedSteps, setExpandedSteps] = useState<Record<number, boolean>>({});
  const totalStepMs = Math.max(
    run.steps.reduce((acc, step) => acc + Math.max(step.duration_ms, 0), 0),
    1,
  );

  function toggleStep(ordinal: number) {
    setExpandedSteps((prev) => ({ ...prev, [ordinal]: !prev[ordinal] }));
  }

  const scoreItems = [
    { key: "c_intent", label: "c_intent", value: run.scores.c_intent },
    { key: "c_evidence", label: "c_evidence", value: run.scores.c_evidence },
    { key: "c_verify", label: "c_verify", value: run.scores.c_verify },
    { key: "combined", label: "combined (gate 0.65)", value: run.scores.combined },
  ];

  const langfuseHref =
    run.langfuse_trace_id && LANGFUSE_HOST
      ? `${LANGFUSE_HOST}/trace/${encodeURIComponent(run.langfuse_trace_id)}`
      : null;

  return (
    <div data-testid="run-detail" style={{ display: "grid", gap: 16 }}>
      {onBack ? (
        <button
          type="button"
          className={`btn-secondary ${styles.mobileBackBtn}`}
          onClick={onBack}
        >
          ← Back to runs
        </button>
      ) : null}

      <div className={styles.detailHead}>
        <div>
          <p className="eyebrow">Run · {run.id}</p>
          <h2>{humanLabel(run.intent ?? "unclassified")}</h2>
        </div>
        <div className={styles.detailHeadActions}>
          <StatusBadge status={run.status} />
          {run.error_code ? (
            <span className="status-badge status-failed">{run.error_code}</span>
          ) : null}
          {langfuseHref ? (
            <a
              className="btn-secondary"
              data-testid="run-langfuse-link"
              href={langfuseHref}
              target="_blank"
              rel="noopener noreferrer"
            >
              Open in Langfuse ↗
            </a>
          ) : run.langfuse_trace_id ? (
            <span className={styles.monoTag} data-testid="run-langfuse-link">
              Trace: {run.langfuse_trace_id}
            </span>
          ) : null}
        </div>
      </div>

      <div className={styles.detailMeta}>
        <span>
          Started <strong>{formatDate(run.started_at)}</strong>
        </span>
        <span>
          Conversation{" "}
          <strong className={styles.monoTag}>{run.conversation_id.slice(0, 8)}</strong>
        </span>
        <span>
          Escalated <strong>{run.escalated ? "Yes" : "No"}</strong>
        </span>
      </div>

      <div className={styles.kpiGrid}>
        <div className={styles.kpiCard}>
          <p className="eyebrow">Latency / TTFT</p>
          <p className={styles.kpiValue}>{formatDuration(run.latency_ms)}</p>
          <p className={styles.kpiSub}>TTFT {formatDuration(run.ttft_ms)}</p>
        </div>
        <div className={styles.kpiCard}>
          <p className="eyebrow">Tokens</p>
          <p className={styles.kpiValue}>{run.prompt_tokens + run.completion_tokens}</p>
          <p className={styles.kpiSub}>
            {run.prompt_tokens} in / {run.completion_tokens} out
          </p>
        </div>
        <div className={styles.kpiCard}>
          <p className="eyebrow">Shadow cost</p>
          <p className={styles.kpiValue}>{formatUsd(run.cost_usd_shadow)}</p>
          <p className={styles.kpiSub}>list-price estimate</p>
        </div>
        <div className={styles.kpiCard}>
          <p className="eyebrow">Config / Sentiment</p>
          <p className={styles.kpiValue}>{run.config_hash.slice(0, 8) || "—"}</p>
          <p className={styles.kpiSub}>{humanLabel(run.sentiment ?? "neutral")}</p>
        </div>
      </div>

      <div className={styles.summaryCard} data-testid="run-scores">
        <p className="eyebrow">Confidence &amp; verification scores</p>
        <div className={styles.scoresGrid} style={{ marginTop: 12 }}>
          {scoreItems.map((item) => {
            const pct =
              item.value !== null && item.value !== undefined
                ? Math.max(0, Math.min(100, item.value * 100))
                : 0;
            return (
              <div key={item.key} className={styles.scoreRow}>
                <div className={styles.scoreHead}>
                  <span>{item.label}</span>
                  <span>{formatScore(item.value)}</span>
                </div>
                <div className={styles.scoreTrack}>
                  <div className={styles.scoreFill} style={{ width: `${pct}%` }} />
                  {item.key === "combined" ? (
                    <span className={styles.scoreThreshold} title="T_conf = 0.65" />
                  ) : null}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div data-testid="run-waterfall" style={{ display: "grid", gap: 8 }}>
        <p className="eyebrow">Node execution waterfall</p>
        {run.steps.length === 0 ? (
          <div className={styles.inspectorCard}>
            <span className={styles.monoTag}>No graph steps recorded for this run.</span>
          </div>
        ) : (
          <div className={styles.waterfallList}>
            {run.steps.map((step) => {
              const widthPct = Math.max(4, Math.round((step.duration_ms / totalStepMs) * 100));
              const open = Boolean(expandedSteps[step.ordinal]);
              return (
                <div
                  key={step.ordinal}
                  className={styles.waterfallStep}
                  data-testid={`waterfall-step-${step.ordinal}`}
                >
                  <button
                    type="button"
                    className={styles.waterfallBtn}
                    aria-expanded={open}
                    onClick={() => toggleStep(step.ordinal)}
                  >
                    <span className={styles.stepLabel}>
                      #{step.ordinal} {step.node}
                    </span>
                    <span className={styles.stepTrack}>
                      <span
                        className={`${styles.stepBar} ${barClassForNode(step.node)}`}
                        style={{ display: "block", width: `${widthPct}%` }}
                      />
                    </span>
                    <span className={styles.stepMs}>{step.duration_ms} ms</span>
                  </button>
                  {open ? (
                    <pre className={styles.jsonPre}>
                      {JSON.stringify(step.payload, null, 2)}
                    </pre>
                  ) : null}
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div data-testid="run-tool-calls" style={{ display: "grid", gap: 8 }}>
        <p className="eyebrow">Tool calls ({run.tool_calls.length})</p>
        {run.tool_calls.length === 0 ? (
          <div className={styles.inspectorCard}>
            <span className={styles.monoTag}>No tools called in this run.</span>
          </div>
        ) : (
          run.tool_calls.map((call, idx) => (
            <div key={`${call.tool_name}-${idx}`} className={styles.inspectorCard}>
              <div className={styles.inspectorHead}>
                <strong>{call.tool_name}</strong>
                <div className={styles.detailHeadActions}>
                  <StatusBadge status={call.outcome} />
                  {call.deny_reason ? (
                    <span className="status-badge status-denied">{call.deny_reason}</span>
                  ) : null}
                  <span className={styles.monoTag}>{call.duration_ms} ms</span>
                </div>
              </div>
              <pre className={styles.jsonPre}>
                {JSON.stringify(
                  { args_masked: call.args_masked, result_masked: call.result_masked },
                  null,
                  2,
                )}
              </pre>
            </div>
          ))
        )}
      </div>

      <div data-testid="run-chunks" style={{ display: "grid", gap: 8 }}>
        <p className="eyebrow">Retrieved chunks ({run.chunks.length})</p>
        {run.chunks.length === 0 ? (
          <div className={styles.inspectorCard}>
            <span className={styles.monoTag}>No policy chunks retrieved in this run.</span>
          </div>
        ) : (
          run.chunks.map((chunk, idx) => (
            <div key={chunk.chunk_id ?? idx} className={styles.inspectorCard}>
              <div className={styles.inspectorHead}>
                <div>
                  <strong>{chunk.title ?? "Policy chunk"}</strong>
                  <div className={styles.monoTag}>
                    {chunk.heading_path ?? chunk.source_path ?? "—"}
                  </div>
                </div>
                <div className={styles.detailHeadActions}>
                  <span className={styles.monoTag}>score {formatScore(chunk.score)}</span>
                  <span className={styles.monoTag}>rrf {formatScore(chunk.fused_score)}</span>
                  <span className={styles.monoTag}>dense {formatScore(chunk.dense_score)}</span>
                  <span className={styles.monoTag}>bm25 {formatScore(chunk.keyword_score)}</span>
                </div>
              </div>
              <pre className={styles.jsonPre}>{chunk.text}</pre>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
