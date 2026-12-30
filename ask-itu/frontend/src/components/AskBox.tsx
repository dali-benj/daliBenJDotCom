/**
 * The question box (REQ-UI-002 item 1, REQ-US-002, LIM-05): the one control the page is built around.
 * Enter asks, Shift+Enter adds a line. While a turn runs the button stops it.
 */

import type { JSX } from "preact";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";

import type { AppConfig } from "../api/types";
import { formatWait, LEGAL_NOTICE, replayReason } from "../state/labels";
import { StopIcon } from "./icons";

interface AskBoxProps {
  config: AppConfig;
  busy: boolean;
  /** True once a question has been asked: the box keeps its place and offers the next question. */
  asked: boolean;
  /** Seconds left before another question may be sent after an HTTP 429, or 0. */
  retryInS: number;
  /** True when the wait is because the visitor has used the questions of the day. */
  dailyLimit?: boolean;
  onAsk: (prompt: string) => void;
  onStop: () => void;
}

/** Show the character count only when the limit is close. */
const COUNTER_FROM = 0.8;

export function AskBox({ config, busy, asked, retryInS, dailyLimit = false, onAsk, onStop }: AskBoxProps): JSX.Element {
  const [draft, setDraft] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);
  const wasBusy = useRef(false);
  const maxChars = config.limits.max_prompt_chars;
  const canAsk = !busy && retryInS === 0 && draft.trim().length > 0;

  // The box grows with the text, up to the height the stylesheet allows.
  useLayoutEffect(() => {
    const element = input.current;
    if (element) {
      element.style.height = "auto";
      element.style.height = `${element.scrollHeight}px`;
    }
  }, [draft]);

  // The Stop button leaves the page when a turn ends; if it held focus, hand focus back to the box.
  useEffect(() => {
    if (wasBusy.current && !busy && document.activeElement === document.body) {
      input.current?.focus({ preventScroll: true });
    }
    wasBusy.current = busy;
  }, [busy]);

  const submit = (): void => {
    if (canAsk) {
      onAsk(draft.trim());
      setDraft("");
    }
  };

  return (
    <form
      class="ask"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <label class="visually-hidden" for="question">
        Your question
      </label>
      <div class="ask__field">
        <textarea
          id="question"
          ref={input}
          class="ask__input"
          rows={1}
          maxLength={maxChars}
          value={draft}
          disabled={busy}
          placeholder={asked ? "Ask another question" : "Ask about a frequency band, a country or a standard"}
          aria-describedby="question-help"
          onInput={(event) => setDraft(event.currentTarget.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
              event.preventDefault();
              submit();
            }
          }}
        />
        {busy ? (
          // Distinct keys: reusing one DOM button would turn Stop into a submit button mid-click.
          <button key="stop" type="button" class="btn btn--danger ask__button" onClick={onStop}>
            <StopIcon />
            Stop
          </button>
        ) : (
          <button key="ask" type="submit" class="btn btn--primary ask__button" disabled={!canAsk}>
            Ask
          </button>
        )}
      </div>
      <p id="question-help" class="ask__help">
        <span class="visually-hidden">Enter asks, Shift+Enter adds a line. </span>
        {retryInS > 0 ? (
          <strong class="ask__wait">
            {dailyLimit ? "You have used all of today\u2019s questions." : "Too many questions in a short time."} You can ask
            again in {formatWait(retryInS)}.{" "}
          </strong>
        ) : null}
        {draft.length >= maxChars * COUNTER_FROM ? (
          <span class="ask__count">
            {draft.length} of {maxChars} characters.{" "}
          </span>
        ) : null}
        {config.llm.available ? (
          <>
            Answers are informational, not legal or regulatory advice. Your question is sent to an external AI service
            {config.llm.model ? <> ({config.llm.model})</> : null}, so do not enter personal or confidential data.
          </>
        ) : (
          <>
            Live answers are switched off right now: {replayReason(config.llm.reason ?? "")}. The examples still work and play
            a recorded answer. Answers are informational, not legal or regulatory advice.
          </>
        )}{" "}
        <span class="ask__legal">{LEGAL_NOTICE}</span>
      </p>
    </form>
  );
}
