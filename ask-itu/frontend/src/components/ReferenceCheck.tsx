/**
 * Reference check (REQ-UI-002 item 3, REQ-US-004): which standards cite which documents, and which
 * of those citations point at an edition that has been replaced. It shows the result of
 * `get_conflict_subgraph` as an outline: each citing document with its citations branching below it.
 * Every verdict has an icon and a text label, never colour alone.
 */

import type { JSX } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";

import type { GraphData, GraphEdge, GraphNode } from "../api/types";
import { safeExternalUrl } from "../api/urls";
import type { GraphTarget } from "../state/citations";
import { CONFLICT_LABELS } from "../state/labels";
import {
  citedText,
  type DocumentGroup,
  groupBySource,
  nodeTone,
  REFERENCE_TYPES,
  scopeSentence,
  tally,
  type Verdict,
  verdictOf,
  verdictSentence,
} from "../graph/model";
import { CopyButton } from "./CopyButton";
import { CheckIcon, ExternalIcon, OctagonIcon, QuestionIcon, WarningIcon } from "./icons";
import { Pill } from "./Pills";

const VERDICT_LABELS: Readonly<Record<Verdict, string>> = {
  replaced: CONFLICT_LABELS.SUPERSEDED_REFERENCE.label,
  inconsistent: CONFLICT_LABELS.VERSION_DRIFT.label,
  unmatched: CONFLICT_LABELS.UNRESOLVED_REFERENCE.label,
  current: "Up to date",
};

export function VerdictIcon({ verdict, size = 14 }: { verdict: Verdict; size?: number }): JSX.Element {
  if (verdict === "replaced") {
    return <OctagonIcon size={size} />;
  }
  if (verdict === "inconsistent") {
    return <WarningIcon size={size} />;
  }
  if (verdict === "unmatched") {
    return <QuestionIcon size={size} />;
  }
  return <CheckIcon size={size} />;
}

function StatusPill({ status }: { status: string }): JSX.Element {
  const tone = nodeTone(status);
  if (tone === "inforce") {
    return <Pill tone="good" icon={<CheckIcon size={13} />} label={status} />;
  }
  if (tone === "superseded") {
    return <Pill tone="bad" icon={<OctagonIcon size={13} />} label={status} />;
  }
  return <Pill tone="neutral" icon={<QuestionIcon size={13} />} label={status} />;
}

/** One bar for the whole check: the share of citations with each verdict, with a labelled key below. */
function TallyBar({ graph }: { graph: GraphData }): JSX.Element | null {
  const counts = tally(graph);
  if (counts.total === 0) {
    return null;
  }
  const parts: { verdict: Verdict; count: number; text: string }[] = [
    { verdict: "replaced" as const, count: counts.replaced, text: "cite a replaced edition" },
    { verdict: "inconsistent" as const, count: counts.inconsistent, text: "cite an inconsistent edition" },
    { verdict: "unmatched" as const, count: counts.unmatched, text: "could not be matched" },
    { verdict: "current" as const, count: counts.current, text: "are up to date" },
  ].filter((part) => part.count > 0);
  const spoken = parts.map((part) => `${part.count} ${part.text}`).join(", ");
  return (
    <div class="tally">
      <div class="tally__bar" role="img" aria-label={`Of ${counts.total} citations: ${spoken}.`}>
        {parts.map((part) => (
          <span key={part.verdict} class={`tally__part tally__part--${part.verdict}`} style={{ flexGrow: part.count }} />
        ))}
      </div>
      <ul class="tally__key">
        {parts.map((part) => (
          <li key={part.verdict} class={`tally__item tally__item--${part.verdict}`}>
            <VerdictIcon verdict={part.verdict} />
            <strong>{part.count}</strong> {part.text}
          </li>
        ))}
      </ul>
    </div>
  );
}

interface ReferenceProps {
  edge: GraphEdge;
  target: GraphNode | null;
  open: boolean;
  selected: boolean;
  onToggle: (open: boolean) => void;
}

function Reference({ edge, target, open, selected, onToggle }: ReferenceProps): JSX.Element {
  const verdict = verdictOf(edge);
  const record = safeExternalUrl(target?.source_url ?? null);
  return (
    <li class={`ref ref--${verdict}${selected ? " ref--selected" : ""}`} data-edge={edge.id} tabIndex={-1}>
      <span class="ref__mark">
        <VerdictIcon verdict={verdict} />
      </span>
      <details open={open} onToggle={(event) => onToggle(event.currentTarget.open)}>
        <summary>
          <span class="ref__line">
            cites <span class="mono ref__target">{citedText(edge)}</span>
            <span class="ref__verdict">{VERDICT_LABELS[verdict]}</span>
          </span>
          <span class="ref__sentence">{verdictSentence(edge, target)}</span>
        </summary>
        <div class="ref__body">
          {target?.title ? <p class="ref__title">{target.title}</p> : null}
          {edge.excerpt ? (
            <figure class="excerpt">
              <figcaption>The citation as written in {edge.source}</figcaption>
              <blockquote>{edge.excerpt}</blockquote>
            </figure>
          ) : null}
          <dl class="prov">
            <dt>Where</dt>
            <dd>
              {edge.source_section ?? "section not recorded"}
              {edge.source_page ? `, page ${edge.source_page}` : ""}
            </dd>
            <dt>Kind of citation</dt>
            <dd>{REFERENCE_TYPES[edge.ref_type] ?? edge.ref_type}</dd>
            {edge.conflict ? (
              <>
                <dt>Finding</dt>
                <dd>
                  <span class="mono">{edge.conflict}</span>. {CONFLICT_LABELS[edge.conflict]?.explanation ?? ""}
                </dd>
              </>
            ) : null}
            <dt>Record</dt>
            <dd class="ref__anchor">
              <span class="mono">{edge.anchor}</span>
              <CopyButton text={edge.anchor} what="citation record" compact />
            </dd>
            {record ? (
              <>
                <dt>Cited document</dt>
                <dd>
                  <a href={record} target="_blank" rel="noopener noreferrer">
                    Official record of {edge.target}
                    <ExternalIcon size={12} />
                  </a>
                </dd>
              </>
            ) : null}
          </dl>
        </div>
      </details>
    </li>
  );
}

interface ReferenceCheckProps {
  graph: GraphData;
  selected: GraphTarget | null;
  /** Increments each time another part of the page asks for `selected` to be brought into view. */
  revealToken: number;
}

export function ReferenceCheck({ graph, selected, revealToken }: ReferenceCheckProps): JSX.Element {
  const [openEdges, setOpenEdges] = useState<ReadonlySet<string>>(new Set());
  const [openCurrent, setOpenCurrent] = useState<ReadonlySet<string>>(new Set());
  const root = useRef<HTMLElement>(null);
  const groups = groupBySource(graph);
  const nodes = new Map(graph.nodes.map((node) => [node.id, node]));

  const setEdge = (id: string, open: boolean): void =>
    setOpenEdges((current) => {
      const next = new Set(current);
      if (open) {
        next.add(id);
      } else {
        next.delete(id);
      }
      return next;
    });

  // A citation chosen elsewhere on the page is opened, and its group of up-to-date citations with it.
  useEffect(() => {
    if (revealToken === 0 || selected === null) {
      return;
    }
    if (selected.kind === "edge") {
      setEdge(selected.id, true);
      const group = groups.find((candidate) => candidate.current.some((edge) => edge.id === selected.id));
      if (group) {
        setOpenCurrent((current) => new Set(current).add(group.id));
      }
    }
    const frame = requestAnimationFrame(() => {
      const selector = selected.kind === "edge" ? `[data-edge="${CSS.escape(selected.id)}"]` : `[data-doc="${CSS.escape(selected.id)}"]`;
      const element = root.current?.querySelector<HTMLElement>(selector);
      if (element) {
        const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        element.scrollIntoView({ block: "center", behavior: reduceMotion ? "auto" : "smooth" });
        element.focus({ preventScroll: true });
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [revealToken]);

  const reference = (edge: GraphEdge): JSX.Element => (
    <Reference
      key={edge.id}
      edge={edge}
      target={nodes.get(edge.target) ?? null}
      open={openEdges.has(edge.id)}
      selected={selected?.kind === "edge" && selected.id === edge.id}
      onToggle={(open) => setEdge(edge.id, open)}
    />
  );

  const currentGroup = (group: DocumentGroup): JSX.Element | null => {
    if (group.current.length === 0) {
      return null;
    }
    const label = `${group.current.length} up-to-date ${group.current.length === 1 ? "citation" : "citations"}`;
    return (
      <li class="ref ref--current ref--more">
        <span class="ref__mark">
          <VerdictIcon verdict="current" />
        </span>
        <details
          open={openCurrent.has(group.id)}
          onToggle={(event) => {
            const open = event.currentTarget.open;
            setOpenCurrent((current) => {
              const next = new Set(current);
              if (open) {
                next.add(group.id);
              } else {
                next.delete(group.id);
              }
              return next;
            });
          }}
        >
          <summary>
            <span class="ref__line">{label}</span>
          </summary>
          <ul class="refs refs--nested">{group.current.map(reference)}</ul>
        </details>
      </li>
    );
  };

  return (
    <section class="refcheck" aria-labelledby="refcheck-title" ref={root}>
      <h3 id="refcheck-title" class="refcheck__title">
        Reference check: do these standards cite outdated documents?
      </h3>
      <p class="refcheck__lead">
        Standards cite other standards. When a cited document gets a new edition, a citation of the old edition points at
        text that has been replaced. {scopeSentence(graph)}
      </p>
      <TallyBar graph={graph} />
      {groups.length === 0 ? (
        <p class="muted">These documents cite no other document of the set.</p>
      ) : (
        <ul class="docs">
          {groups.map((group) => (
            <li
              key={group.id}
              class={`doc${selected?.kind === "node" && selected.id === group.id ? " doc--selected" : ""}`}
              data-doc={group.id}
              tabIndex={-1}
            >
              <div class="doc__head">
                <span class="doc__id mono">{group.id}</span>
                {group.node ? <StatusPill status={group.node.status} /> : null}
                {group.node?.title ? <span class="doc__title">{group.node.title}</span> : null}
              </div>
              <ul class="refs">
                {group.findings.map(reference)}
                {currentGroup(group)}
              </ul>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
