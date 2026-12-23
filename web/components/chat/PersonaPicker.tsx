"use client";

import { API_URL } from "@/lib/api";
import type { Persona } from "@/lib/api";

import styles from "./Chat.module.css";

interface PersonaPickerProps {
  personas: Persona[];
  loading: boolean;
  error: string | null;
  selected: Persona | null;
  starting: boolean;
  onSelect: (persona: Persona) => void;
  onStart: (persona: Persona) => void;
  onRetryPersonas: () => void;
}

export function PersonaPicker({
  personas,
  loading,
  error,
  selected,
  starting,
  onSelect,
  onStart,
  onRetryPersonas,
}: PersonaPickerProps) {
  return (
    <section className={styles.picker} aria-label="Choose a demo customer">
      <p className={styles.lede}>
        Pick a customer. Each one exercises a different part of the agent:
        clean order lookups, refund windows, high-value orders and unhappy
        customers.
      </p>

      {loading ? (
        <div className={styles.personaGrid} aria-busy="true">
          {[0, 1, 2, 3, 4].map((key) => (
            <div className={styles.personaSkeleton} key={key} />
          ))}
        </div>
      ) : null}

      {error ? (
        <div className="banner" role="alert">
          <span>
            Can&apos;t reach the API at {API_URL}. Start it with{" "}
            <code>make dev</code>, then retry.
          </span>
          <button type="button" className="btn-secondary" onClick={onRetryPersonas}>
            Retry connection
          </button>
        </div>
      ) : null}

      <div className={styles.personaGrid}>
        {personas.map((persona) => {
          const active = selected?.persona_id === persona.persona_id;
          return (
            <button
              key={persona.persona_id}
              type="button"
              className={`${styles.personaOption}${active ? ` ${styles.personaOptionActive}` : ""}`}
              data-testid={`persona-${persona.persona_id}`}
              aria-pressed={active}
              onClick={() => onSelect(persona)}
            >
              <span className={styles.personaTop}>
                <span className={styles.personaName}>{persona.display_name}</span>
                <span className={styles.tier}>{persona.tier}</span>
              </span>
              <span className={styles.personaBlurb}>{persona.blurb}</span>
              <span className={styles.personaExample}>
                “{persona.example_prompts[0]}”
              </span>
            </button>
          );
        })}
      </div>

      <div className={styles.pickerFoot}>
        <p>
          The demo login issues a short-lived customer token. Orders are scoped
          to that customer in SQL.
        </p>
        <button
          className="btn-primary"
          type="button"
          data-testid="start-chat"
          disabled={!selected || starting}
          onClick={() => selected && onStart(selected)}
        >
          {starting ? "Starting…" : "Start conversation"}
        </button>
      </div>
    </section>
  );
}
