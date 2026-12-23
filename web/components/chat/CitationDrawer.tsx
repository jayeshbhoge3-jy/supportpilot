"use client";

import { useRef } from "react";

import type { KbChunk } from "@/lib/api";
import { useFocusTrap } from "@/lib/useFocusTrap";

import type { Citation } from "./MessageBubble";
import styles from "./Chat.module.css";

interface CitationDrawerProps {
  citation: Citation | null;
  chunk: KbChunk | null;
  loading: boolean;
  error: string | null;
  onClose: () => void;
  onRetry: () => void;
}

export function CitationDrawer({
  citation,
  chunk,
  loading,
  error,
  onClose,
  onRetry,
}: CitationDrawerProps) {
  const drawerRef = useRef<HTMLElement | null>(null);
  const closeRef = useRef<HTMLButtonElement | null>(null);

  useFocusTrap(Boolean(citation), drawerRef, onClose, closeRef);

  if (!citation) return null;

  return (
    <div
      className={styles.drawerBackdrop}
      data-testid="citation-drawer"
      onClick={onClose}
    >
      <aside
        ref={drawerRef}
        className={styles.drawer}
        role="dialog"
        aria-modal="true"
        aria-labelledby="citation-drawer-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className={styles.drawerHead}>
          <p className="eyebrow">Source [{citation.n}]</p>
          <button
            ref={closeRef}
            className={styles.drawerClose}
            type="button"
            data-testid="citation-drawer-close"
            aria-label="Close source"
            onClick={onClose}
          >
            ×
          </button>
        </div>

        <h2 id="citation-drawer-title">{chunk?.title ?? citation.title}</h2>
        <p className={styles.citationPath}>
          {chunk?.heading_path ?? citation.heading_path}
        </p>

        {loading ? (
          <p className={styles.citationPath} aria-live="polite">
            Loading source…
          </p>
        ) : null}

        {error ? (
          <div className="banner banner-error" role="alert">
            <span>{error}</span>
            <button type="button" className="btn-secondary" onClick={onRetry}>
              Retry fetch
            </button>
          </div>
        ) : null}

        {chunk ? (
          <>
            <p className={styles.citationText}>{chunk.text}</p>
            <p className={styles.citationMeta}>
              {chunk.source_path} · version {chunk.doc_version}
            </p>
          </>
        ) : null}
      </aside>
    </div>
  );
}
