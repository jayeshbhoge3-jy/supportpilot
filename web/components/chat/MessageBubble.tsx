"use client";

import styles from "./Chat.module.css";

export interface ToolChip {
  id: string;
  name: string;
  ok: boolean | null;
}

export interface Citation {
  n: number;
  chunk_id: string;
  title: string;
  heading_path: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "human_agent";
  content: string;
  tools: ToolChip[];
  citations: Citation[];
  streaming: boolean;
}

const TOOL_LABELS: Record<string, string> = {
  lookup_order: "Looking up order",
  list_recent_orders: "Checking recent orders",
  check_refund_eligibility: "Checking refund eligibility",
  request_refund: "Issuing refund",
  create_ticket: "Creating ticket",
  get_ticket: "Checking ticket",
};

function toolLabel(name: string): string {
  return TOOL_LABELS[name] ?? name.replaceAll("_", " ");
}

interface MessageBubbleProps {
  message: ChatMessage;
  customerName: string;
  onOpenCitation: (citation: Citation, triggerEl: HTMLButtonElement | null) => void;
}

export function MessageBubble({
  message,
  customerName,
  onOpenCitation,
}: MessageBubbleProps) {
  function renderText() {
    if (message.citations.length === 0) {
      return message.content;
    }
    const byNumber = new Map(
      message.citations.map((citation) => [citation.n, citation]),
    );
    return message.content.split(/(\[\d+\])/g).map((part, index) => {
      const match = /^\[(\d+)\]$/.exec(part);
      if (!match) {
        return part;
      }
      const citation = byNumber.get(Number(match[1]));
      if (!citation) {
        return part;
      }
      return (
        <button
          key={`${message.id}-citation-${index}`}
          type="button"
          className={styles.citationMarker}
          data-testid="citation-marker"
          aria-label={`Open source ${citation.n}: ${citation.title}`}
          title={`${citation.title} · ${citation.heading_path}`}
          onClick={(event) => onOpenCitation(citation, event.currentTarget)}
        >
          [{citation.n}]
        </button>
      );
    });
  }

  const roleClass =
    message.role === "user"
      ? styles.messageUser
      : message.role === "human_agent"
        ? styles.messageHumanAgent
        : styles.messageAssistant;

  const testId =
    message.role === "assistant"
      ? "message-assistant"
      : message.role === "human_agent"
        ? "message-human-agent"
        : "message-user";

  return (
    <article className={`${styles.message} ${roleClass}`} data-testid={testId}>
      <p className={styles.messageRole}>
        {message.role === "user"
          ? customerName
          : message.role === "human_agent"
            ? "Teammate"
            : "SupportPilot"}
      </p>

      {message.tools.length > 0 ? (
        <div className={styles.tools}>
          {message.tools.map((tool) => (
            <span
              className={`${styles.toolChip}${
                tool.ok === null ? ` ${styles.toolPending}` : ""
              }${tool.ok === false ? ` ${styles.toolFailed}` : ""}`}
              key={tool.id}
              data-testid="tool-chip"
            >
              <span className={styles.toolDot} aria-hidden="true" />
              {toolLabel(tool.name)}
              {tool.ok === false ? " · not found" : ""}
            </span>
          ))}
        </div>
      ) : null}

      {message.content ? (
        <p className={styles.messageText}>{renderText()}</p>
      ) : message.streaming ? (
        <span className={styles.typing} aria-label="Agent is typing">
          <span />
          <span />
          <span />
        </span>
      ) : null}

      {message.role === "assistant" && message.citations.length > 0 && !message.streaming ? (
        <div className={styles.sourceChipsRow} data-testid="citation-source-chips">
          <span className={styles.sourceLabel}>Sources:</span>
          {message.citations.map((citation) => (
            <button
              key={`${message.id}-chip-${citation.n}`}
              type="button"
              className={styles.sourceChip}
              onClick={(event) => onOpenCitation(citation, event.currentTarget)}
            >
              [{citation.n}] {citation.title}
            </button>
          ))}
        </div>
      ) : null}
    </article>
  );
}
