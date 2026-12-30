/**
 * The numbered list of sources under an answer (REQ-FN-403, REQ-US-003). Each number in the answer
 * text points to one row here: a readable name, where the record comes from and its official page.
 */

import type { JSX } from "preact";

import type { GraphTarget } from "../state/citations";
import type { Source } from "../state/sources";
import { ExternalIcon } from "./icons";

interface SourcesProps {
  sources: readonly Source[];
  selectedAnchor: string | null;
  /** With the technical view open, a row also offers the lookup that returned the record. */
  hood: boolean;
  referenceTarget: (anchor: string) => GraphTarget | null;
  onShowLookup: (callId: string) => void;
  onShowReference: (target: GraphTarget) => void;
}

export function sourceElementId(n: number): string {
  return `source-${n}`;
}

export function Sources({ sources, selectedAnchor, hood, referenceTarget, onShowLookup, onShowReference }: SourcesProps): JSX.Element | null {
  if (sources.length === 0) {
    return null;
  }
  return (
    <section class="cited" aria-labelledby="sources-title">
      <h3 id="sources-title" class="cited__title">
        Sources
      </h3>
      <ol class="cited__list">
        {sources.map((source) => {
          const target = hood ? referenceTarget(source.anchor) : null;
          const isUrl = /^https:\/\//i.test(source.anchor);
          const showLookup = hood && source.callId !== null;
          return (
            <li
              key={source.anchor}
              id={sourceElementId(source.n)}
              class={`source${selectedAnchor === source.anchor ? " source--selected" : ""}`}
              tabIndex={-1}
            >
              <span class="source__n" aria-hidden="true">
                {source.n}
              </span>
              <div class="source__body">
                <p class="source__label">{source.label}</p>
                <p class="source__meta">
                  {source.origin}
                  {source.origin && !isUrl && source.label !== source.anchor ? ", " : ""}
                  {!isUrl && source.label !== source.anchor ? (
                    <>
                      record <span class="mono">{source.anchor}</span>
                    </>
                  ) : null}
                </p>
                {source.url || showLookup || target ? (
                  <p class="source__actions">
                    {source.url ? (
                      <a href={source.url} target="_blank" rel="noopener noreferrer">
                        Official record
                        <ExternalIcon size={12} />
                      </a>
                    ) : null}
                    {showLookup ? (
                      <button type="button" class="btn btn--link" onClick={() => onShowLookup(source.callId ?? "")}>
                        Show the lookup
                      </button>
                    ) : null}
                    {target ? (
                      <button type="button" class="btn btn--link" onClick={() => onShowReference(target)}>
                        Show in the reference check
                      </button>
                    ) : null}
                  </p>
                ) : null}
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
