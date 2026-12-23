"use client";

import { useEffect, useState } from "react";

import type { PendingConfirmation } from "@/lib/api";

import styles from "./Chat.module.css";

export interface ConfirmationState extends PendingConfirmation {
  assistantId: string;
  idempotencyKey: string;
}

interface ConfirmationCardProps {
  confirmation: ConfirmationState;
  deciding: boolean;
  streaming: boolean;
  onDecide: (decision: "approve" | "decline") => void;
  onDismissExpired: () => void;
}

export function ConfirmationCard({
  confirmation,
  deciding,
  streaming,
  onDecide,
  onDismissExpired,
}: ConfirmationCardProps) {
  const [expired, setExpired] = useState(() => {
    if (!confirmation.expires_at) return false;
    return new Date(confirmation.expires_at).getTime() <= Date.now();
  });

  useEffect(() => {
    if (!confirmation.expires_at) return;
    const target = new Date(confirmation.expires_at).getTime();
    if (Number.isNaN(target)) return;
    const remaining = target - Date.now();
    if (remaining <= 0) {
      const immediate = window.setTimeout(() => setExpired(true), 0);
      return () => window.clearTimeout(immediate);
    }
    const timer = window.setTimeout(() => setExpired(true), remaining);
    return () => window.clearTimeout(timer);
  }, [confirmation.expires_at]);

  return (
    <div className={styles.confirmationCard} data-testid="confirmation-card">
      <div className={styles.confirmationHead}>
        <p className="eyebrow">
          {confirmation.kind === "ticket" ? "Ticket approval" : "Refund approval"}
        </p>
        {confirmation.expires_at ? (
          <span className={styles.confirmationExpiry}>
            {expired
              ? "Expired"
              : `Expires ${new Date(confirmation.expires_at).toLocaleTimeString([], {
                  hour: "2-digit",
                  minute: "2-digit",
                })}`}
          </span>
        ) : null}
      </div>
      <p className={styles.confirmationTitle}>{confirmation.title}</p>
      {confirmation.amount ? (
        <p className={styles.confirmationDetail}>
          {confirmation.order_number ? `Order ${confirmation.order_number} · ` : ""}
          <strong>${confirmation.amount}</strong>
        </p>
      ) : confirmation.order_number ? (
        <p className={styles.confirmationDetail}>
          Order {confirmation.order_number}
        </p>
      ) : null}
      <p className={styles.confirmationCopy}>
        {expired
          ? "This confirmation window expired. Ask again if you still want to proceed."
          : "Nothing is created until you choose. This request expires shortly."}
      </p>
      <div className={styles.confirmationActions}>
        {expired ? (
          <button
            className="btn-secondary"
            type="button"
            onClick={onDismissExpired}
          >
            Dismiss expired request
          </button>
        ) : (
          <>
            <button
              className="btn-primary"
              type="button"
              data-testid="confirm-approve"
              disabled={deciding || streaming}
              onClick={() => onDecide("approve")}
            >
              {deciding ? "Working…" : "Approve"}
            </button>
            <button
              className="btn-secondary"
              type="button"
              data-testid="confirm-decline"
              disabled={deciding || streaming}
              onClick={() => onDecide("decline")}
            >
              Decline
            </button>
          </>
        )}
      </div>
    </div>
  );
}
