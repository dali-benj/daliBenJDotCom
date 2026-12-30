/**
 * Status pills and suite chips (REQ-US-004): every status has an icon and a text label, never colour alone.
 */

import type { JSX } from "preact";

import type { CacheStatus, Suite, VerificationStatus } from "../api/types";
import { CACHE_LABELS, SUITE_NAMES, VERIFICATION_LABELS } from "../state/labels";
import { CacheIcon, CheckIcon, ClockIcon, CorpusIcon, LiveIcon, NotFoundIcon, TruncatedIcon, WarningIcon } from "./icons";

type Tone = "good" | "info" | "neutral" | "warn" | "bad";

interface PillProps {
  tone: Tone;
  icon: JSX.Element;
  label: string;
  title?: string;
}

export function Pill({ tone, icon, label, title }: PillProps): JSX.Element {
  return (
    <span class={`pill pill--${tone}`} title={title}>
      {icon}
      <span>{label}</span>
    </span>
  );
}

const CACHE_STYLE: Readonly<Record<CacheStatus, { tone: Tone; icon: JSX.Element }>> = {
  LIVE: { tone: "good", icon: <LiveIcon size={13} /> },
  CACHE_HIT: { tone: "info", icon: <CacheIcon size={13} /> },
  LOCAL_CORPUS: { tone: "neutral", icon: <CorpusIcon size={13} /> },
  STALE_FALLBACK: { tone: "warn", icon: <ClockIcon size={13} /> },
};

export function CachePill({ status }: { status: CacheStatus }): JSX.Element {
  const style = CACHE_STYLE[status];
  const text = CACHE_LABELS[status];
  return <Pill tone={style.tone} icon={style.icon} label={text.label} title={text.help} />;
}

const VERIFICATION_STYLE: Readonly<Record<VerificationStatus, { tone: Tone; icon: JSX.Element }>> = {
  VERIFIED_EXACT: { tone: "good", icon: <CheckIcon size={13} /> },
  PARTIAL_MATCH: { tone: "warn", icon: <WarningIcon size={13} /> },
  NOT_FOUND: { tone: "neutral", icon: <NotFoundIcon size={13} /> },
};

export function VerificationPill({ status }: { status: VerificationStatus }): JSX.Element {
  const style = VERIFICATION_STYLE[status];
  const text = VERIFICATION_LABELS[status];
  return <Pill tone={style.tone} icon={style.icon} label={text.label} title={text.help} />;
}

export function TruncatedPill({ total }: { total: number | null }): JSX.Element {
  return (
    <Pill
      tone="warn"
      icon={<TruncatedIcon size={13} />}
      label={total !== null ? `Shortened: ${total} available` : "Shortened"}
      title="The governance layer cut the largest list to keep the payload under the size limit"
    />
  );
}

export function SuiteChip({ suite }: { suite: Suite }): JSX.Element {
  return (
    <span class={`suite suite--${suite.toLowerCase()}`} title={`Suite ${suite}: ${SUITE_NAMES[suite]}`}>
      <span class="visually-hidden">Suite </span>
      {suite}
    </span>
  );
}
