/**
 * One-click example questions under the question box (REQ-UI-004, REQ-US-001).
 * The example that uses all three data domains is listed first.
 */

import type { JSX } from "preact";

import type { HeroPrompt } from "../api/types";

interface ExamplesProps {
  prompts: readonly HeroPrompt[];
  disabled: boolean;
  activePromptId: string | null;
  /** One row of short buttons. Used once a question has been asked, so the answer gets the room. */
  compact: boolean;
  onRun: (prompt: HeroPrompt) => void;
}

/** The cross-domain example first, then the order the backend sent. */
export function orderPrompts(prompts: readonly HeroPrompt[]): HeroPrompt[] {
  return [...prompts].sort((a, b) => Number(b.is_hero) - Number(a.is_hero));
}

export function Examples({ prompts, disabled, activePromptId, compact, onRun }: ExamplesProps): JSX.Element {
  return (
    <nav class={`examples${compact ? " examples--compact" : ""}`} aria-labelledby="examples-title">
      <h2 id="examples-title" class="examples__title">
        {compact ? "Examples" : "Or try an example"}
      </h2>
      <ul class="examples__list">
        {orderPrompts(prompts).map((prompt) => (
          <li key={prompt.id}>
            <button
              type="button"
              class={`example${activePromptId === prompt.id ? " example--active" : ""}`}
              disabled={disabled}
              aria-current={activePromptId === prompt.id ? "true" : undefined}
              title={compact ? prompt.subtitle : undefined}
              onClick={() => onRun(prompt)}
            >
              <span class="example__question">{prompt.title}</span>
              {compact ? null : <span class="example__about">{prompt.subtitle}</span>}
            </button>
          </li>
        ))}
      </ul>
    </nav>
  );
}
