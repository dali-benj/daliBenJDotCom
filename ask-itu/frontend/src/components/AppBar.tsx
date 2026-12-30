/**
 * Top application bar (SAD VC-07.1, VC-07.3; REQ-DC-008, REQ-DC-009, REQ-DC-010).
 * Holds the original project mark, the title, the persistent unofficial badge and two in-app utility buttons.
 * It contains no link: nothing here navigates outside the application.
 */

import type { JSX } from "preact";

import { Mark } from "./icons";

export const UNOFFICIAL_BADGE = "Unofficial prototype, not an ITU service";

interface AppBarProps {
  onConnect?: () => void;
  onScope?: () => void;
}

export function AppBar({ onConnect, onScope }: AppBarProps): JSX.Element {
  return (
    <header class="topbar">
      <div class="topbar__inner">
        <div class="topbar__brand">
          <Mark size={30} />
          <h1 class="topbar__title">One-ITU Intelligence Gateway</h1>
        </div>
        <p class="badge-unofficial">{UNOFFICIAL_BADGE}</p>
        {onConnect && onScope ? (
          <div class="topbar__actions">
            <button type="button" class="btn btn--plain" aria-haspopup="dialog" onClick={onScope}>
              What it covers
            </button>
            <button type="button" class="btn btn--plain" aria-haspopup="dialog" onClick={onConnect}>
              For developers
            </button>
          </div>
        ) : null}
      </div>
    </header>
  );
}
