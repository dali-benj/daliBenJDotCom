/**
 * Accessible modal built on the native <dialog> element (REQ-UI-005, REQ-US-004).
 * showModal() makes the rest of the page inert (focus stays inside) and closes on Escape;
 * this component adds Tab wrapping, backdrop click and returning focus to the opener.
 */

import type { ComponentChildren, JSX } from "preact";
import { useEffect, useRef } from "preact/hooks";

import { CloseIcon } from "./icons";

const FOCUSABLE = 'a[href], button:not([disabled]), summary, textarea, input, select, [tabindex]:not([tabindex="-1"])';

/**
 * True when Tab can reach the element. Content of a closed <details> keeps a layout box in current
 * browsers (it is hidden with content-visibility), so a size or offsetParent test is not enough.
 */
function isReachable(element: HTMLElement): boolean {
  const closed = element.closest("details:not([open])");
  if (closed && !(element.tagName === "SUMMARY" && element.parentElement === closed)) {
    return false;
  }
  return typeof element.checkVisibility === "function" ? element.checkVisibility() : element.offsetParent !== null;
}

interface DialogProps {
  id: string;
  title: string;
  open: boolean;
  onClose: () => void;
  wide?: boolean;
  children: ComponentChildren;
}

export function Dialog({ id, title, open, onClose, wide = false, children }: DialogProps): JSX.Element {
  const ref = useRef<HTMLDialogElement>(null);
  const opener = useRef<Element | null>(null);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) {
      return;
    }
    if (open && !dialog.open) {
      opener.current = document.activeElement;
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  const restoreFocus = (): void => {
    if (opener.current instanceof HTMLElement) {
      opener.current.focus();
    }
    opener.current = null;
  };

  const onKeyDown = (event: KeyboardEvent): void => {
    const dialog = ref.current;
    if (event.key !== "Tab" || !dialog) {
      return;
    }
    const focusable = Array.from(dialog.querySelectorAll<HTMLElement>(FOCUSABLE)).filter(isReachable);
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (!first || !last) {
      event.preventDefault();
      return;
    }
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };

  return (
    <dialog
      ref={ref}
      id={id}
      class={`dialog${wide ? " dialog--wide" : ""}`}
      aria-labelledby={`${id}-title`}
      onClose={() => {
        restoreFocus();
        onClose();
      }}
      onKeyDown={onKeyDown}
      onClick={(event) => {
        // A click on the backdrop targets the dialog element itself, not its content.
        if (event.target === ref.current) {
          ref.current?.close();
        }
      }}
    >
      <div class="dialog__panel">
        <header class="dialog__header">
          <h2 id={`${id}-title`}>{title}</h2>
          <button type="button" class="btn btn--icon" aria-label={`Close ${title}`} onClick={() => ref.current?.close()}>
            <CloseIcon />
          </button>
        </header>
        <div class="dialog__body">{open ? children : null}</div>
      </div>
    </dialog>
  );
}
