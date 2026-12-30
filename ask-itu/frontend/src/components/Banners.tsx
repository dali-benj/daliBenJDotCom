/**
 * Non-blocking degradation banners (REQ-UI-006, SAD VC-04.2). Each banner names the degraded source
 * and says in plain words what that means for the answer.
 * The container is always in the DOM so that additions are announced politely by screen readers.
 */

import type { JSX } from "preact";

import { sourceName } from "../state/labels";
import type { Banner } from "../state/reducer";
import { CloseIcon, OctagonIcon, WarningIcon } from "./icons";

interface BannersProps {
  banners: readonly Banner[];
  onDismiss: (id: string) => void;
}

export function Banners({ banners, onDismiss }: BannersProps): JSX.Element {
  return (
    <div class="banners" role="status" aria-live="polite" aria-label="Service status">
      {banners.map((banner) => (
        <div key={banner.id} class={`banner banner--${banner.level}`}>
          {banner.level === "error" ? <OctagonIcon /> : <WarningIcon />}
          <p class="banner__text">
            <strong>{banner.level === "error" ? "Unavailable" : "Source problem"}: </strong>
            <span class="banner__source">{sourceName(banner.source)}.</span> {banner.message}{" "}
            <code class="banner__code">{banner.code}</code>
          </p>
          <button
            type="button"
            class="btn btn--icon banner__close"
            aria-label={`Dismiss notice about ${sourceName(banner.source)}`}
            onClick={() => onDismiss(banner.id)}
          >
            <CloseIcon size={14} />
          </button>
        </div>
      ))}
    </div>
  );
}
