"use client";

import { useCallback, useEffect, useState } from "react";
import type { ChangeEvent } from "react";

import { ConfirmDialog } from "@/components/shared/ConfirmDialog";
import { StatusBadge } from "@/components/shared/StatusBadge";
import {
  ApiError,
  archiveKbDocument,
  fetchKbDocuments,
  reindexKb,
  uploadKbDocument,
} from "@/lib/api";
import type { AdminIdentity, KbDocument } from "@/lib/api";
import { formatDate } from "@/lib/format";

import styles from "./Admin.module.css";

interface KbViewProps {
  token: string;
  admin: AdminIdentity;
  onUnauthorized: () => void;
}

const MAX_BYTES = 2 * 1024 * 1024;
const ALLOWED_EXT = [".md", ".txt", ".pdf"];

function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return "Knowledge base operation failed.";
}

export function KbView({ token, admin, onUnauthorized }: KbViewProps) {
  const [docs, setDocs] = useState<KbDocument[]>([]);
  const [statusFilter, setStatusFilter] = useState("active");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [unavailable, setUnavailable] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [archiveTarget, setArchiveTarget] = useState<KbDocument | null>(null);

  const canWrite = admin.role === "admin";

  const loadDocs = useCallback(async () => {
    setLoading(true);
    try {
      const items = await fetchKbDocuments(token, statusFilter);
      setDocs(items);
      setUnavailable(false);
      setError(null);
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) {
        onUnauthorized();
      } else if (cause instanceof ApiError && cause.status === 404) {
        setUnavailable(true);
      } else {
        setError(messageOf(cause));
      }
    } finally {
      setLoading(false);
    }
  }, [token, statusFilter, onUnauthorized]);

  useEffect(() => {
    const init = window.setTimeout(() => void loadDocs(), 0);
    return () => window.clearTimeout(init);
  }, [loadDocs]);

  async function handleUpload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || !canWrite) return;
    const lower = file.name.toLowerCase();
    if (!ALLOWED_EXT.some((ext) => lower.endsWith(ext))) {
      setError("Unsupported file type. Upload a .md, .txt, or .pdf file.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setError("File exceeds the 2 MB upload limit.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const created = await uploadKbDocument(token, file);
      setNotice(`Ingested "${created.title}" (v${created.version}, ${created.chunk_count} chunks).`);
      await loadDocs();
    } catch (cause) {
      setError(messageOf(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleReindex() {
    if (!canWrite) return;
    setBusy(true);
    setError(null);
    try {
      const res = await reindexKb(token);
      setNotice(
        res.chunks !== undefined
          ? `Reindexed ${res.chunks} active chunks into ChromaDB and BM25.`
          : "Reindex triggered successfully.",
      );
    } catch (cause) {
      setError(messageOf(cause));
    } finally {
      setBusy(false);
    }
  }

  async function confirmArchive() {
    if (!archiveTarget || !canWrite) return;
    setBusy(true);
    setError(null);
    try {
      await archiveKbDocument(token, archiveTarget.id);
      setNotice(`Archived "${archiveTarget.title}".`);
      setArchiveTarget(null);
      await loadDocs();
    } catch (cause) {
      setError(messageOf(cause));
    } finally {
      setBusy(false);
    }
  }

  const filtered = docs.filter((doc) => {
    const q = search.trim().toLowerCase();
    if (!q) return true;
    return (
      doc.title.toLowerCase().includes(q) || doc.source_path.toLowerCase().includes(q)
    );
  });

  return (
    <>
      <section className={styles.headingRow}>
        <div>
          <p className="eyebrow">Retrieval corpus</p>
          <h1>Knowledge base</h1>
          <p className={styles.intro}>
            Manage Northlane Store policy documents, upload new Markdown/text/PDF sources, and rebuild vector + BM25 indexes.
          </p>
        </div>
        <div className={styles.detailHeadActions}>
          <button
            type="button"
            className="btn-secondary"
            data-testid="kb-reindex"
            disabled={!canWrite || busy || unavailable}
            onClick={() => void handleReindex()}
          >
            Reindex KB
          </button>
          <label
            className="btn-primary"
            data-testid="kb-upload-btn"
            style={{
              cursor: !canWrite || busy || unavailable ? "not-allowed" : "pointer",
              opacity: !canWrite || busy || unavailable ? 0.55 : 1,
            }}
          >
            {busy ? "Ingesting…" : "Upload document"}
            <input
              type="file"
              accept=".md,.txt,.pdf"
              hidden
              disabled={!canWrite || busy || unavailable}
              onChange={(event) => void handleUpload(event)}
            />
          </label>
        </div>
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

      {unavailable ? (
        <div className={styles.panelCard}>
          <strong>Admin KB endpoints not enabled on this API version</strong>
          <p className={styles.intro}>
            Ingest documents via CLI: <code>uv run python -m supportpilot.cli.ingest</code>
          </p>
        </div>
      ) : (
        <div className={styles.panelCard}>
          <div className={styles.runsFiltersBar} style={{ padding: 0, border: 0 }}>
            <div className={styles.filterField}>
              <label htmlFor="kb-status">Status</label>
              <select
                id="kb-status"
                value={statusFilter}
                onChange={(event) => setStatusFilter(event.target.value)}
              >
                <option value="active">Active</option>
                <option value="archived">Archived</option>
                <option value="all">All</option>
              </select>
            </div>
            <div className={styles.filterField}>
              <label htmlFor="kb-search">Search</label>
              <input
                id="kb-search"
                type="search"
                placeholder="Filter by title or path…"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
              />
            </div>
          </div>

          {loading && docs.length === 0 ? (
            <div className={styles.empty} aria-busy="true">
              Loading documents…
            </div>
          ) : filtered.length === 0 ? (
            <div className={styles.empty}>
              <strong>No knowledge-base documents</strong>
              <span>
                Upload a Markdown, text, or PDF policy document to index it for retrieval.
              </span>
            </div>
          ) : (
            <div className={styles.tableWrap}>
              <table className={styles.table} data-testid="kb-table">
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Version</th>
                    <th>Chunks</th>
                    <th>Status</th>
                    <th>Created</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((doc) => (
                    <tr key={doc.id}>
                      <td>
                        <strong>{doc.title}</strong>
                        <div className={styles.monoTag}>{doc.source_path}</div>
                      </td>
                      <td className={styles.monoTag}>v{doc.version}</td>
                      <td className={styles.monoTag}>{doc.chunk_count}</td>
                      <td>
                        <StatusBadge status={doc.status} />
                      </td>
                      <td>{formatDate(doc.created_at)}</td>
                      <td>
                        {doc.status === "active" ? (
                          <button
                            type="button"
                            className="btn-secondary"
                            data-testid={`kb-archive-${doc.id}`}
                            disabled={!canWrite || busy}
                            onClick={() => setArchiveTarget(doc)}
                          >
                            Archive
                          </button>
                        ) : (
                          <span className={styles.monoTag}>Archived</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      <ConfirmDialog
        open={Boolean(archiveTarget)}
        title={archiveTarget ? `Archive ${archiveTarget.title}?` : "Archive document?"}
        body="Archived documents are removed from retrieval indexes immediately. You can re-upload to restore."
        confirmLabel="Archive document"
        keepLabel="Keep document"
        busy={busy}
        onConfirm={() => void confirmArchive()}
        onClose={() => setArchiveTarget(null)}
      />
    </>
  );
}
