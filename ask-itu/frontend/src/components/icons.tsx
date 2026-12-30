/**
 * Inline SVG icons drawn for this project (REQ-DC-008: no third-party or protected marks).
 * Icons are decorative: every use sits next to a text label, so they are hidden from assistive technology.
 */

import type { ComponentChildren, JSX } from "preact";

interface IconProps {
  size?: number;
  class?: string;
}

function Icon({ size = 16, class: className, children }: IconProps & { children: ComponentChildren }): JSX.Element {
  return (
    <svg
      class={className ? `icon ${className}` : "icon"}
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      stroke-width="1.6"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {children}
    </svg>
  );
}

/** Project mark: three linked nodes with a signal arc. Original geometry, also used for the favicon. */
export function Mark({ size = 32 }: { size?: number }): JSX.Element {
  return (
    <svg class="mark" width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <rect width="32" height="32" rx="7" fill="#0F2942" />
      <path d="M15 10.5 9 22.5h14L17 10.5" fill="none" stroke="#FFFFFF" stroke-width="1.7" stroke-linejoin="round" />
      <path d="M21.2 6.2a6.4 6.4 0 0 1 3.6 3.6" fill="none" stroke="#009EDB" stroke-width="1.7" stroke-linecap="round" />
      <circle cx="16" cy="9.5" r="3.3" fill="#009EDB" />
      <circle cx="9" cy="22.5" r="2.7" fill="#0F2942" stroke="#FFFFFF" stroke-width="1.7" />
      <circle cx="23" cy="22.5" r="2.7" fill="#0F2942" stroke="#FFFFFF" stroke-width="1.7" />
    </svg>
  );
}

export const CheckIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="m3.5 8.5 3 3 6-7" />
  </Icon>
);

export const WarningIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M8 2.2 14.4 13.5H1.6L8 2.2Z" />
    <path d="M8 6.6v3.2M8 11.6v.1" />
  </Icon>
);

export const OctagonIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M5.5 1.8h5l3.7 3.7v5l-3.7 3.7h-5L1.8 10.5v-5L5.5 1.8Z" />
    <path d="M8 5v3.6M8 10.9v.1" />
  </Icon>
);

export const InfoIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <circle cx="8" cy="8" r="6.2" />
    <path d="M8 7.4v3.6M8 5v.1" />
  </Icon>
);

export const QuestionIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <circle cx="8" cy="8" r="6.2" />
    <path d="M6.3 6.3a1.8 1.8 0 1 1 2.6 1.6c-.6.3-.9.7-.9 1.3M8 11.3v.1" />
  </Icon>
);

export const NotFoundIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <circle cx="8" cy="8" r="6.2" />
    <path d="m3.7 12.3 8.6-8.6" />
  </Icon>
);

export const LiveIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <circle cx="8" cy="8" r="2" fill="currentColor" />
    <path d="M4.3 4.3a5.2 5.2 0 0 0 0 7.4M11.7 4.3a5.2 5.2 0 0 1 0 7.4" />
  </Icon>
);

export const CacheIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <ellipse cx="8" cy="4" rx="5" ry="2" />
    <path d="M3 4v8c0 1.1 2.2 2 5 2s5-.9 5-2V4M3 8c0 1.1 2.2 2 5 2s5-.9 5-2" />
  </Icon>
);

export const CorpusIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M3 2.5h7.5a2 2 0 0 1 2 2v9H5a2 2 0 0 1-2-2v-9ZM3 11.5a2 2 0 0 1 2-2h7.5M6 5.5h3.5" />
  </Icon>
);

export const ClockIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <circle cx="8" cy="8" r="6.2" />
    <path d="M8 4.5V8l2.4 1.6" />
  </Icon>
);

export const CopyIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <rect x="5.5" y="5.5" width="8" height="8" rx="1.5" />
    <path d="M10.5 5.5v-2a1 1 0 0 0-1-1h-6a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2" />
  </Icon>
);

export const CloseIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="m3.5 3.5 9 9M12.5 3.5l-9 9" />
  </Icon>
);

export const PlusIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M8 3v10M3 8h10" />
  </Icon>
);

export const MinusIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M3 8h10" />
  </Icon>
);

export const FitIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10" />
  </Icon>
);

export const ExternalIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M9 2.5h4.5V7M13.5 2.5 7.5 8.5M11.5 9.5v3a1 1 0 0 1-1 1h-7a1 1 0 0 1-1-1v-7a1 1 0 0 1 1-1h3" />
  </Icon>
);

export const PlugIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M5.5 2v3M10.5 2v3M4 5h8v2.5a4 4 0 0 1-8 0V5ZM8 11.5V14" />
  </Icon>
);

export const ScopeIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <rect x="2.5" y="2.5" width="11" height="11" rx="1.5" />
    <path d="M5.5 6h5M5.5 8.5h5M5.5 11h3" />
  </Icon>
);

export const SendIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M2.5 8h10M8.5 4l4 4-4 4" />
  </Icon>
);

export const StopIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <rect x="4" y="4" width="8" height="8" rx="1" fill="currentColor" />
  </Icon>
);

export const ReplayIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M2.8 8a5.2 5.2 0 1 0 1.6-3.8M2.5 2.5v3h3" />
  </Icon>
);

export const TruncatedIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M2.5 4h11M2.5 8h7M2.5 12h3M11 11l3 3M14 11l-3 3" />
  </Icon>
);

export const ArrowIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="M2 8h11M9 4l4 4-4 4" />
  </Icon>
);

export const ChevronIcon = (props: IconProps): JSX.Element => (
  <Icon {...props}>
    <path d="m6 3.5 4.5 4.5L6 12.5" />
  </Icon>
);
