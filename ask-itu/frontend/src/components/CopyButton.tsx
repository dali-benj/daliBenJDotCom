/**
 * Copy-to-clipboard button for endpoint URLs, client snippets and provenance JSON (REQ-US-003).
 */

import type { JSX } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";

import { CheckIcon, CopyIcon } from "./icons";

type CopyState = "idle" | "copied" | "failed";

/** navigator.clipboard needs a secure context; the textarea path covers plain-http development. */
async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to the selection-based copy.
  }
  const scratch = document.createElement("textarea");
  scratch.value = text;
  scratch.setAttribute("readonly", "");
  scratch.style.position = "fixed";
  scratch.style.opacity = "0";
  document.body.appendChild(scratch);
  scratch.select();
  let copied = false;
  try {
    copied = document.execCommand("copy");
  } catch {
    copied = false;
  }
  scratch.remove();
  return copied;
}

interface CopyButtonProps {
  /** Text to copy, or a function so large JSON is only serialised on demand. */
  text: string | (() => string);
  /** What is copied, e.g. "endpoint URL". Used in the accessible name. */
  what: string;
  compact?: boolean;
}

export function CopyButton({ text, what, compact = false }: CopyButtonProps): JSX.Element {
  const [state, setState] = useState<CopyState>("idle");
  const timer = useRef<number | null>(null);

  useEffect(
    () => () => {
      if (timer.current !== null) {
        window.clearTimeout(timer.current);
      }
    },
    [],
  );

  const onClick = async (): Promise<void> => {
    const copied = await copyText(typeof text === "function" ? text() : text);
    setState(copied ? "copied" : "failed");
    if (timer.current !== null) {
      window.clearTimeout(timer.current);
    }
    timer.current = window.setTimeout(() => setState("idle"), 2000);
  };

  const label = state === "copied" ? "Copied" : state === "failed" ? "Copy failed" : "Copy";
  return (
    <button
      type="button"
      class={`btn btn--quiet copy-btn${compact ? " copy-btn--compact" : ""}`}
      onClick={() => void onClick()}
      aria-label={`Copy ${what}`}
    >
      {state === "copied" ? <CheckIcon size={14} /> : <CopyIcon size={14} />}
      <span aria-live="polite">{label}</span>
    </button>
  );
}
