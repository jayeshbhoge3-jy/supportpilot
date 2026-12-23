import { humanLabel } from "@/lib/format";

interface StatusBadgeProps {
  status: string;
}

const ALLOWED = new Set([
  "open",
  "pending",
  "claimed",
  "running",
  "resolved",
  "completed",
  "active",
  "ok",
  "passed",
  "escalated",
  "failed",
  "blocked",
  "denied",
  "error",
  "archived",
]);

export function StatusBadge({ status }: StatusBadgeProps) {
  const normalized = ALLOWED.has(status) ? status : "open";
  return <span className={`status-badge status-${normalized}`}>{humanLabel(status)}</span>;
}
