"use client";

import { useState } from "react";
import type { FormEvent } from "react";

import styles from "./Chat.module.css";

interface ComposerProps {
  input: string;
  streaming: boolean;
  disabled: boolean;
  placeholder: string;
  suggestions: string[];
  hasMessages: boolean;
  onChange: (value: string) => void;
  onSend: (text: string) => void;
  onStop: () => void;
}

export function Composer({
  input,
  streaming,
  disabled,
  placeholder,
  suggestions,
  hasMessages,
  onChange,
  onSend,
  onStop,
}: ComposerProps) {
  const [showSuggestions, setShowSuggestions] = useState(false);

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onSend(input);
  }

  const visibleSuggestions = suggestions.length > 0 && (!hasMessages || showSuggestions);

  return (
    <>
      {suggestions.length > 0 ? (
        <div className={styles.suggestionsBar}>
          {hasMessages ? (
            <div className={styles.suggestionsHeader}>
              <button
                type="button"
                className="btn-secondary"
                data-testid="toggle-suggestions"
                aria-expanded={showSuggestions}
                onClick={() => setShowSuggestions((prev) => !prev)}
              >
                {showSuggestions ? "Hide suggested prompts" : "Suggested prompts"}
              </button>
            </div>
          ) : null}
          {visibleSuggestions ? (
            <div className={styles.suggestions}>
              {suggestions.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className={styles.suggestion}
                  onClick={() => {
                    setShowSuggestions(false);
                    onSend(prompt);
                  }}
                  disabled={streaming || disabled}
                >
                  {prompt}
                </button>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}

      <form className={styles.composer} onSubmit={onSubmit}>
        <label className="sr-only" htmlFor="message">
          Message
        </label>
        <textarea
          id="message"
          data-testid="composer"
          value={input}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              onSend(input);
            }
          }}
          placeholder={placeholder}
          maxLength={2000}
          rows={2}
          disabled={streaming || disabled}
        />
        <div className={styles.composerFoot}>
          <div className={styles.composerMeta}>
            <span className={styles.hintDesktop}>
              Enter to send · Shift + Enter for a new line
            </span>
            <span
              data-testid="composer-char-count"
              className={input.length >= 1900 ? styles.charDanger : undefined}
            >
              {input.length} / 2000
            </span>
          </div>
          <div className={styles.composerActions}>
            {streaming ? (
              <button
                type="button"
                className="btn-secondary"
                data-testid="stop-button"
                onClick={onStop}
              >
                Stop
              </button>
            ) : null}
            <button
              className="btn-primary"
              type="submit"
              data-testid="send-button"
              disabled={streaming || disabled || !input.trim()}
            >
              Send
            </button>
          </div>
        </div>
      </form>
    </>
  );
}
