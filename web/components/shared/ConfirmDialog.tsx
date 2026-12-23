"use client";

import { useRef } from "react";

import { useFocusTrap } from "@/lib/useFocusTrap";

interface ConfirmDialogProps {
  open: boolean;
  title: string;
  body: string;
  confirmLabel: string;
  keepLabel?: string;
  busy?: boolean;
  onConfirm: () => void;
  onClose: () => void;
}

export function ConfirmDialog({
  open,
  title,
  body,
  confirmLabel,
  keepLabel = "Keep document",
  busy = false,
  onConfirm,
  onClose,
}: ConfirmDialogProps) {
  const panelRef = useRef<HTMLDivElement | null>(null);
  const cancelRef = useRef<HTMLButtonElement | null>(null);

  useFocusTrap(open, panelRef, onClose, cancelRef);

  if (!open) return null;

  return (
    <div className="modal-backdrop" data-testid="confirm-dialog" onClick={onClose}>
      <div
        className="modal-card"
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="confirm-dialog-title"
        onClick={(event) => event.stopPropagation()}
      >
        <h2 id="confirm-dialog-title">{title}</h2>
        <p>{body}</p>
        <div className="modal-actions">
          <button
            ref={cancelRef}
            type="button"
            className="btn-secondary"
            data-testid="confirm-dialog-cancel"
            disabled={busy}
            onClick={onClose}
          >
            {keepLabel}
          </button>
          <button
            type="button"
            className="btn-danger"
            data-testid="confirm-dialog-confirm"
            disabled={busy}
            onClick={onConfirm}
          >
            {busy ? "Working…" : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
