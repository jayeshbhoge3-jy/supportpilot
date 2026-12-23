"use client";

import Link from "next/link";
import { useCallback, useEffect, useState, useSyncExternalStore } from "react";

import { adminLogin, adminLogout, ApiError } from "@/lib/api";
import type { AdminIdentity } from "@/lib/api";
import { humanLabel } from "@/lib/format";

import styles from "./Admin.module.css";
import { AdminLogin } from "./AdminLogin";
import { EscalationsView } from "./EscalationsView";
import { EvalsView } from "./EvalsView";
import { KbView } from "./KbView";
import { RunsView } from "./RunsView";

interface AdminSession {
  token: string;
  expiresAt: string;
  admin: AdminIdentity;
}

type AdminTab = "escalations" | "runs" | "kb" | "evals";

const TABS: { id: AdminTab; label: string }[] = [
  { id: "escalations", label: "Escalations" },
  { id: "runs", label: "Runs" },
  { id: "kb", label: "Knowledge Base" },
  { id: "evals", label: "Evals" },
];

const SESSION_KEY = "supportpilot.admin.session";
const SESSION_EVENT = "supportpilot:admin-session-change";
let cachedSessionValue: string | null | undefined;
let cachedSession: AdminSession | null = null;

function subscribeSession(listener: () => void): () => void {
  window.addEventListener(SESSION_EVENT, listener);
  return () => window.removeEventListener(SESSION_EVENT, listener);
}

// BF-07: ALWAYS re-validate expiresAt even when cachedSessionValue matches!
function getSavedSession(): AdminSession | null {
  if (typeof window === "undefined") return null;
  const saved = window.sessionStorage.getItem(SESSION_KEY);
  if (saved !== cachedSessionValue) {
    cachedSessionValue = saved;
    try {
      cachedSession = saved ? (JSON.parse(saved) as AdminSession) : null;
    } catch {
      cachedSession = null;
    }
  }
  if (cachedSession && new Date(cachedSession.expiresAt).getTime() <= Date.now()) {
    window.sessionStorage.removeItem(SESSION_KEY);
    cachedSessionValue = null;
    cachedSession = null;
  }
  return cachedSession;
}

function getServerSession(): AdminSession | null {
  return null;
}

function notifySessionChanged(): void {
  window.dispatchEvent(new Event(SESSION_EVENT));
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return "Something went wrong. Please try again.";
}

export default function AdminConsole() {
  const session = useSyncExternalStore(
    subscribeSession,
    getSavedSession,
    getServerSession,
  );
  const [activeTab, setActiveTab] = useState<AdminTab>("escalations");
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [openEscalationsCount, setOpenEscalationsCount] = useState<number | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [loginError, setLoginError] = useState<string | null>(null);
  const [loginNotice, setLoginNotice] = useState<string | null>(null);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    const tab = params.get("tab");
    const runId = params.get("runId");
    if (tab === "escalations" || tab === "runs" || tab === "kb" || tab === "evals") {
      window.setTimeout(() => setActiveTab(tab), 0);
    }
    if (runId) {
      window.setTimeout(() => setSelectedRunId(runId), 0);
    }
  }, []);

  const syncUrl = useCallback((tab: AdminTab, runId: string | null = null) => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams();
    params.set("tab", tab);
    if (tab === "runs" && runId) {
      params.set("runId", runId);
    }
    window.history.replaceState(null, "", `/admin?${params.toString()}`);
  }, []);

  const clearSession = useCallback(() => {
    if (typeof window !== "undefined") {
      window.sessionStorage.removeItem(SESSION_KEY);
      cachedSessionValue = null;
      cachedSession = null;
      notifySessionChanged();
    }
  }, []);

  useEffect(() => {
    if (!session) return;
    const expiresIn = new Date(session.expiresAt).getTime() - Date.now();
    const expiryTimer = window.setTimeout(() => {
      clearSession();
      setLoginNotice("Your admin session expired. Sign in again to continue.");
    }, Math.max(0, expiresIn));
    return () => window.clearTimeout(expiryTimer);
  }, [session, clearSession]);

  async function handleLogin(email: string, password: string) {
    setBusy("login");
    setLoginError(null);
    setLoginNotice(null);
    try {
      const result = await adminLogin(email, password);
      const next: AdminSession = {
        token: result.access_token,
        expiresAt: result.expires_at,
        admin: result.admin,
      };
      window.sessionStorage.setItem(SESSION_KEY, JSON.stringify(next));
      cachedSessionValue = null;
      notifySessionChanged();
    } catch (cause) {
      setLoginError(messageOf(cause));
    } finally {
      setBusy(null);
    }
  }

  async function signOut() {
    if (!session) return;
    setBusy("logout");
    try {
      await adminLogout(session.token);
    } catch {
      // Stateless logout: drop token locally regardless.
    } finally {
      clearSession();
      setBusy(null);
      setLoginError(null);
      setLoginNotice("You are signed out.");
    }
  }

  const handleUnauthorized = useCallback(() => {
    clearSession();
    setLoginError("Your admin session expired. Sign in again to continue.");
  }, [clearSession]);

  function switchTab(tab: AdminTab, runId: string | null = null) {
    setActiveTab(tab);
    setSelectedRunId(runId);
    syncUrl(tab, runId);
  }

  if (!session) {
    return (
      <AdminLogin
        busy={busy === "login"}
        error={loginError}
        notice={loginNotice}
        onLogin={(email, password) => void handleLogin(email, password)}
      />
    );
  }

  return (
    <main id="main-content" className={styles.shell}>
      <header className={styles.topbar}>
        <Link className={styles.brand} href="/" aria-label="SupportPilot customer chat">
          <span className={styles.brandMark} aria-hidden="true">
            SP
          </span>
          <span className={styles.brandText}>
            <strong>SupportPilot</strong>
            <small>Northlane teammate console</small>
          </span>
        </Link>

        <div className={styles.account}>
          <div className={styles.accountMeta}>
            <strong>{session.admin.display_name}</strong>
            <span className={styles.roleBadge}>{humanLabel(session.admin.role)}</span>
          </div>
          <button
            className="btn-secondary"
            type="button"
            data-testid="admin-signout"
            onClick={() => void signOut()}
            disabled={busy === "logout"}
          >
            {busy === "logout" ? "Signing out…" : "Sign out"}
          </button>
        </div>
      </header>

      <nav
        className={styles.tabBar}
        role="tablist"
        aria-label="Admin sections"
        data-testid="admin-tabs"
      >
        {TABS.map((tab, index) => {
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              data-testid={`admin-tab-${tab.id}`}
              className={`${styles.tabBtn}${active ? ` ${styles.tabBtnActive}` : ""}`}
              onClick={() => switchTab(tab.id)}
              onKeyDown={(event) => {
                if (event.key === "ArrowRight") {
                  event.preventDefault();
                  switchTab(TABS[(index + 1) % TABS.length].id);
                } else if (event.key === "ArrowLeft") {
                  event.preventDefault();
                  switchTab(TABS[(index - 1 + TABS.length) % TABS.length].id);
                }
              }}
            >
              <span>{tab.label}</span>
              {tab.id === "escalations" && openEscalationsCount !== null ? (
                <span className={styles.tabCount}>{openEscalationsCount}</span>
              ) : null}
            </button>
          );
        })}
      </nav>

      {session.admin.role === "read_only" ? (
        <div className="banner" role="note">
          Read-only access: you can inspect runs, transcripts, KB, and evals, but cannot mutate escalations or KB documents.
        </div>
      ) : null}

      {activeTab === "escalations" ? (
        <EscalationsView
          token={session.token}
          admin={session.admin}
          onUnauthorized={handleUnauthorized}
          onInspectRun={(runId) => switchTab("runs", runId)}
          onOpenCountChange={setOpenEscalationsCount}
        />
      ) : null}

      {activeTab === "runs" ? (
        <RunsView
          token={session.token}
          initialRunId={selectedRunId}
          onUnauthorized={handleUnauthorized}
          onSelectRunUrl={(runId) => syncUrl("runs", runId)}
        />
      ) : null}

      {activeTab === "kb" ? (
        <KbView
          token={session.token}
          admin={session.admin}
          onUnauthorized={handleUnauthorized}
        />
      ) : null}

      {activeTab === "evals" ? (
        <EvalsView token={session.token} onUnauthorized={handleUnauthorized} />
      ) : null}

      <footer className={styles.footer}>
        <Link href="/">← Customer chat</Link>
        <span>Demo workspace · Northlane Store</span>
      </footer>
    </main>
  );
}
