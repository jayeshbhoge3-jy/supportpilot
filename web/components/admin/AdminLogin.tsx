"use client";

import Link from "next/link";
import { useState } from "react";
import type { FormEvent } from "react";

import { DEMO_MODE } from "@/lib/api";

import styles from "./Admin.module.css";

interface AdminLoginProps {
  busy: boolean;
  error: string | null;
  notice: string | null;
  onLogin: (email: string, password: string) => void;
}

export function AdminLogin({ busy, error, notice, onLogin }: AdminLoginProps) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onLogin(email.trim(), password);
  }

  return (
    <main id="main-content" className={styles.loginShell}>
      <Link className={styles.backLink} href="/">
        ← Back to customer chat
      </Link>
      <section className={styles.loginCard}>
        <div className={styles.brandMark} aria-hidden="true">
          SP
        </div>
        <p className="eyebrow">Northlane Store · teammate access</p>
        <h1>Admin sign in</h1>
        <p className={styles.intro}>
          Sign in to inspect agent runs, review handoffs, and manage the knowledge base.
        </p>

        {DEMO_MODE ? (
          <div className="banner banner-info" role="note">
            <span>
              Demo credentials: <code>admin@supportpilot.demo</code> /{" "}
              <code>supportpilot-demo</code>
            </span>
          </div>
        ) : null}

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

        <form
          className={styles.form}
          style={{ marginTop: 20 }}
          data-testid="admin-login-form"
          onSubmit={onSubmit}
        >
          <label htmlFor="admin-email">Email</label>
          <input
            id="admin-email"
            data-testid="admin-email"
            type="email"
            autoComplete="username"
            required
            value={email}
            onChange={(event) => setEmail(event.target.value)}
          />
          <label htmlFor="admin-password">Password</label>
          <input
            id="admin-password"
            data-testid="admin-password"
            type="password"
            autoComplete="current-password"
            required
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
          <button
            className="btn-primary"
            type="submit"
            data-testid="admin-login-submit"
            disabled={busy}
          >
            {busy ? "Signing in…" : "Sign in"}
          </button>
        </form>
      </section>
    </main>
  );
}
