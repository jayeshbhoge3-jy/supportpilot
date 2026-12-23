"use client";

import Link from "next/link";
import { useState } from "react";

import { formatRelativeTime } from "@/lib/format";
import type { ConversationListItem, Customer, Persona } from "@/lib/api";

import styles from "./Chat.module.css";

export type AgentHealth = "online" | "degraded" | "offline";

interface RailProps {
  health: AgentHealth;
  demoMode: boolean;
  customer: Customer | null;
  persona: Persona | null;
  conversations: ConversationListItem[];
  activeConversationId: string | null;
  busy: boolean;
  isPicker: boolean;
  onSelectConversation: (conversationId: string) => void;
  onNewConversation: () => void;
  onChangeCustomer: () => void;
  onOpenRecruiter: () => void;
}

export function Rail({
  health,
  demoMode,
  customer,
  persona,
  conversations,
  activeConversationId,
  busy,
  isPicker,
  onSelectConversation,
  onNewConversation,
  onChangeCustomer,
  onOpenRecruiter,
}: RailProps) {
  const [menuOpen, setMenuOpen] = useState(false);

  const healthLabel =
    health === "online"
      ? demoMode
        ? "Agent online · demo mode"
        : "Agent online"
      : health === "degraded"
        ? "Agent degraded"
        : "API offline";

  return (
    <aside className={styles.rail} aria-label="Workspace navigation">
      <div className={styles.railTop}>
        <div className={styles.brand}>
          <span className={styles.brandMark} aria-hidden="true">
            SP
          </span>
          <div>
            <p className={styles.brandName}>SupportPilot</p>
            <p className={styles.brandSub}>Northlane Store</p>
          </div>
        </div>
        <button
          type="button"
          className={styles.mobileMenuBtn}
          data-testid="mobile-rail-toggle"
          aria-expanded={menuOpen}
          onClick={() => setMenuOpen((prev) => !prev)}
        >
          {menuOpen ? "Close" : "Menu"}
        </button>
      </div>

      <div
        className={`${styles.railBody}${!menuOpen && !isPicker ? ` ${styles.railBodyCollapsed}` : ""}`}
      >
        <div className={styles.railStatus} data-testid="agent-health-pill">
          <span
            className={`${styles.dot}${
              health === "degraded"
                ? ` ${styles.dotDegraded}`
                : health === "offline"
                  ? ` ${styles.dotOffline}`
                  : ""
            }`}
            aria-hidden="true"
          />
          {healthLabel}
        </div>

        {customer ? (
          <div className={styles.personaCard}>
            <p className={styles.railEyebrow}>Signed in as</p>
            <p className={styles.personaCardName}>{customer.display_name}</p>
            <p className={styles.personaMeta}>
              {customer.tier} tier · {persona?.persona_id ?? customer.persona_id ?? "demo"}
            </p>
            <button
              className={styles.textButton}
              type="button"
              onClick={() => {
                setMenuOpen(false);
                onChangeCustomer();
              }}
            >
              Change customer
            </button>
          </div>
        ) : (
          <p className={styles.railCopy}>
            Choose a demo customer to see how the agent handles order questions,
            PII, refunds and handoffs.
          </p>
        )}

        {customer && conversations.length > 0 ? (
          <div className={styles.convoSection}>
            <p className={styles.railEyebrow}>Conversations</p>
            <div className={styles.convoList} data-testid="conversation-list">
              {conversations.map((item) => {
                const active = item.id === activeConversationId;
                return (
                  <button
                    key={item.id}
                    type="button"
                    data-testid={`conversation-item-${item.id}`}
                    className={`${styles.convoItem}${active ? ` ${styles.convoItemActive}` : ""}`}
                    disabled={busy}
                    onClick={() => {
                      setMenuOpen(false);
                      onSelectConversation(item.id);
                    }}
                  >
                    <span className={styles.convoRow}>
                      <span className={styles.convoTitle}>
                        {item.summary?.trim() || "Support conversation"}
                      </span>
                      <span className={styles.convoMeta}>{item.status}</span>
                    </span>
                    <span className={styles.convoMeta}>
                      {formatRelativeTime(item.updated_at)}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        ) : null}

        <div className={styles.railSpacer} />

        <button
          type="button"
          className={styles.railLinkBtn}
          data-testid="recruiter-mode-toggle"
          onClick={() => {
            setMenuOpen(false);
            onOpenRecruiter();
          }}
        >
          <span>Recruiter tour</span>
          <span aria-hidden="true">→</span>
        </button>

        <Link className={styles.railLinkBtn} href="/admin">
          <span>Teammate console</span>
          <span aria-hidden="true">↗</span>
        </Link>

        {customer ? (
          <button
            className={styles.railLinkBtn}
            type="button"
            data-testid="new-conversation"
            onClick={() => {
              setMenuOpen(false);
              onNewConversation();
            }}
            disabled={busy}
          >
            <span>New conversation</span>
            <span aria-hidden="true">+</span>
          </button>
        ) : null}

        <p className={styles.railFoot}>
          Synthetic demo data only. Conversations retained for 14 days — do not enter real PII.
        </p>
      </div>
    </aside>
  );
}
