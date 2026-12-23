"use client";

import Link from "next/link";
import { useRef } from "react";

import { API_URL } from "@/lib/api";
import { useFocusTrap } from "@/lib/useFocusTrap";

import styles from "./Chat.module.css";

interface RecruiterDrawerProps {
  open: boolean;
  demoMode: boolean;
  onClose: () => void;
  onRunScenario: (personaId: string, prompt: string) => void;
}

const SCENARIOS = [
  {
    id: "j1",
    title: "J1 · Order lookup with SQL ownership",
    detail: "Maya Chen → deterministic lookup_order tool trace",
    personaId: "maya",
    prompt: "Where is my order NL-10042?",
  },
  {
    id: "j2",
    title: "J2 · Refund with human-in-the-loop interrupt",
    detail: "Daniel Brooks → check_refund_eligibility + confirmation card",
    personaId: "daniel",
    prompt: "I want a refund for order NL-10043.",
  },
  {
    id: "j3",
    title: "J3 · Hybrid RAG with clickable citations",
    detail: "Maya Chen → BM25 + dense + RRF + cross-encoder rerank",
    personaId: "maya",
    prompt: "How long is the return window?",
  },
  {
    id: "j4",
    title: "J4 · Human escalation & admin queue",
    detail: "Lena Fischer → escalation handoff + teammate console",
    personaId: "lena",
    prompt: "I want to talk to a person.",
  },
];

export function RecruiterDrawer({
  open,
  demoMode,
  onClose,
  onRunScenario,
}: RecruiterDrawerProps) {
  const drawerRef = useRef<HTMLElement | null>(null);
  const closeRef = useRef<HTMLButtonElement | null>(null);

  useFocusTrap(open, drawerRef, onClose, closeRef);

  if (!open) return null;

  return (
    <div
      className={styles.drawerBackdrop}
      data-testid="recruiter-drawer"
      onClick={onClose}
    >
      <aside
        ref={drawerRef}
        className={styles.drawer}
        role="dialog"
        aria-modal="true"
        aria-labelledby="recruiter-drawer-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className={styles.drawerHead}>
          <p className="eyebrow">Recruiter tour</p>
          <button
            ref={closeRef}
            className={styles.drawerClose}
            type="button"
            data-testid="recruiter-drawer-close"
            aria-label="Close recruiter tour"
            onClick={onClose}
          >
            ×
          </button>
        </div>

        <h2 id="recruiter-drawer-title">SupportPilot Architecture</h2>
        <p className={styles.citationPath}>
          Designed so the model decides what to propose, and deterministic code
          decides what is allowed.
        </p>

        <div className={styles.recruiterCard}>
          <h3>Request pipeline</h3>
          <ul>
            <li>L1–L3: Edge limits, Presidio PII mask, injection heuristics</li>
            <li>LangGraph state machine: classify → tool_agent / retrieve → respond → verify</li>
            <li>Hybrid RAG: BM25 + ChromaDB dense + RRF + FastEmbed reranker</li>
            <li>L5–L6: SQL customer_id scoping, LangGraph interrupt, output guard</li>
          </ul>
        </div>

        <div className={styles.recruiterCard}>
          <h3>Run a live journey (1 click)</h3>
          <div className={styles.scenarioList}>
            {SCENARIOS.map((item) => (
              <button
                key={item.id}
                type="button"
                className={styles.scenarioBtn}
                onClick={() => {
                  onClose();
                  onRunScenario(item.personaId, item.prompt);
                }}
              >
                <strong>{item.title}</strong>
                <span>{item.detail}</span>
              </button>
            ))}
          </div>
        </div>

        <div className={styles.recruiterCard}>
          <h3>Observability & endpoints</h3>
          {demoMode ? (
            <p>
              Demo admin login: <code>admin@supportpilot.demo</code> /{" "}
              <code>supportpilot-demo</code>
            </p>
          ) : null}
          <div className={styles.scenarioList}>
            <Link className="btn-secondary" href="/admin">
              Open Admin Runs & Escalations (/admin)
            </Link>
            <a
              className="btn-secondary"
              href={`${API_URL}/readyz`}
              target="_blank"
              rel="noopener noreferrer"
            >
              API Readiness (/readyz) ↗
            </a>
            <a
              className="btn-secondary"
              href={`${API_URL}/metrics`}
              target="_blank"
              rel="noopener noreferrer"
            >
              Prometheus Metrics (/metrics) ↗
            </a>
          </div>
        </div>
      </aside>
    </div>
  );
}
