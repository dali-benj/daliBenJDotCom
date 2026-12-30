/**
 * "Under the hood" (REQ-UI-002 items 2 and 3, REQ-US-003, REQ-FN-402): how an answer was produced.
 * Hidden until the visitor asks for it. Three steps in order: the language model, the lookups it
 * requested (each MCP tool call with its arguments, latency, cache and verification status, the
 * provenance block and the raw Governance & Provenance Envelope), and the citation check.
 * The reference check follows when a lookup of the turn returned citations between standards.
 */

import type { JSX } from "preact";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";

import type { AppConfig, GraphData } from "../api/types";
import { safeExternalUrl } from "../api/urls";
import { anchorSourceUrls, type GraphTarget, graphTargetForAnchor } from "../state/citations";
import { formatBytes, formatDuration, formatLatency, formatUtc, replayReason, sourceName, toolAction } from "../state/labels";
import type { ToolCall, TurnPhase, TurnState } from "../state/reducer";
import { isBusy } from "../state/reducer";
import { CopyButton } from "./CopyButton";
import { CheckIcon, ExternalIcon, OctagonIcon } from "./icons";
import { JsonView, prettyJson } from "./JsonView";
import { CachePill, Pill, TruncatedPill, VerificationPill } from "./Pills";
import { ReferenceCheck } from "./ReferenceCheck";

const ANCHORS_SHOWN = 12;
const INITIATORS: Readonly<Record<ToolCall["initiatedBy"], string>> = {
  llm: "chosen by the language model",
  orchestrator: "run by the gateway",
  script: "run from the recording",
};

interface AnchorListProps {
  call: ToolCall;
  graph: GraphData | null;
  highlighted: string | null;
  /** Official pages the gateway reported for the records cited in the answer (`citations` event). */
  citedUrls: ReadonlyMap<string, string>;
  onGraphTarget: (target: GraphTarget) => void;
}

function AnchorList({ call, graph, highlighted, citedUrls, onGraphTarget }: AnchorListProps): JSX.Element {
  const [expanded, setExpanded] = useState(false);
  const envelope = call.result?.envelope ?? null;
  const anchors = envelope?.provenance?.exact_anchors ?? [];
  const recordUrls = useMemo(() => anchorSourceUrls(envelope), [envelope]);
  // A cited record must be visible even when it sits past the collapsed part of the list.
  const showAll = expanded || (highlighted !== null && anchors.indexOf(highlighted) >= ANCHORS_SHOWN);
  const visible = showAll ? anchors : anchors.slice(0, ANCHORS_SHOWN);
  if (anchors.length === 0) {
    return <span class="muted">none</span>;
  }
  return (
    <>
      <ul class="anchors">
        {visible.map((anchor) => {
          const href = safeExternalUrl(anchor) ?? citedUrls.get(anchor) ?? recordUrls.get(anchor) ?? null;
          const target = graphTargetForAnchor(anchor, graph);
          return (
            <li key={anchor} class={`anchor${highlighted === anchor ? " anchor--highlighted" : ""}`}>
              {href ? (
                <a href={href} target="_blank" rel="noopener noreferrer" title="Open the official source in a new tab">
                  {anchor}
                  <ExternalIcon size={11} />
                </a>
              ) : (
                <span>{anchor}</span>
              )}
              {target ? (
                <button type="button" class="anchor__jump" onClick={() => onGraphTarget(target)}>
                  Show in the reference check
                </button>
              ) : null}
            </li>
          );
        })}
      </ul>
      {anchors.length > ANCHORS_SHOWN && !showAll ? (
        <button type="button" class="btn btn--link" onClick={() => setExpanded(true)}>
          Show all {anchors.length} records
        </button>
      ) : null}
    </>
  );
}

interface LookupProps extends Omit<AnchorListProps, "highlighted"> {
  phase: TurnPhase;
  selected: boolean;
  highlightedAnchor: string | null;
  /** Changes when the page asks for this lookup to be opened. */
  revealToken: number;
}

function Lookup({ call, phase, selected, highlightedAnchor, revealToken, graph, citedUrls, onGraphTarget }: LookupProps): JSX.Element {
  const [open, setOpen] = useState(false);
  const [rawOpen, setRawOpen] = useState(false);
  const result = call.result;
  const envelope = result?.envelope ?? null;
  const provenance = envelope?.provenance ?? null;
  const running = result === null && isBusy(phase);
  const note = typeof envelope?.data?.message === "string" ? envelope.data.message : null;

  useEffect(() => {
    if (selected && revealToken > 0) {
      setOpen(true);
    }
  }, [selected, revealToken]);

  return (
    <li
      id={`call-${call.callId}`}
      class={`lookup${selected ? " lookup--selected" : ""}${result?.isError ? " lookup--error" : ""}`}
      tabIndex={-1}
    >
      <details open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
        <summary>
          <span class="lookup__action">{toolAction(call.tool)}</span>
          <span class="lookup__tool mono">{call.tool}</span>
          <span class="lookup__state">
            {running ? (
              <>
                <span class="spinner" aria-hidden="true" />
                Running
              </>
            ) : result ? (
              <span class="lookup__latency" title="Execution time measured by the gateway">
                {formatLatency(result.latencyMs)}
              </span>
            ) : (
              <span class="muted">No result received</span>
            )}
          </span>
        </summary>
        <div class="lookup__body">
          {result ? (
            <div class="lookup__pills">
              {result.cacheStatus ? <CachePill status={result.cacheStatus} /> : null}
              {result.verificationStatus ? <VerificationPill status={result.verificationStatus} /> : null}
              {result.truncated ? <TruncatedPill total={envelope?.total_available ?? null} /> : null}
              {result.isError ? <Pill tone="bad" icon={<OctagonIcon size={13} />} label="Lookup failed" /> : null}
            </div>
          ) : null}

          <div class="lookup__section">
            <h5>
              What was asked <span class="muted">({INITIATORS[call.initiatedBy]})</span>
            </h5>
            <JsonView value={call.arguments} label={`Arguments of ${call.tool}`} maxHeight={160} />
          </div>

          {envelope?.error ? (
            <div class="lookup__error">
              <p>
                <strong class="mono">{envelope.error.code}</strong> {envelope.error.message}
              </p>
              {envelope.error.hint ? <p class="muted">Hint: {envelope.error.hint}</p> : null}
            </div>
          ) : null}

          {note ? <p class="lookup__note">{note}</p> : null}

          {provenance ? (
            <div class="lookup__section">
              <h5>Where the result comes from</h5>
              <dl class="prov">
                <dt>Source</dt>
                <dd>
                  {sourceName(provenance.source_system)} <span class="mono muted">{provenance.source_system}</span>
                </dd>
                <dt>Document or endpoint</dt>
                <dd class="mono prov__wrap">{provenance.document_or_endpoint}</dd>
                <dt>Edition or fetched</dt>
                <dd>{formatUtc(provenance.edition_or_fetched_utc)}</dd>
                {envelope?.total_available != null ? (
                  <>
                    <dt>Records available</dt>
                    <dd>{envelope.total_available}</dd>
                  </>
                ) : null}
                <dt>Citable records</dt>
                <dd>
                  <AnchorList
                    call={call}
                    graph={graph}
                    highlighted={selected ? highlightedAnchor : null}
                    citedUrls={citedUrls}
                    onGraphTarget={onGraphTarget}
                  />
                </dd>
              </dl>
            </div>
          ) : null}

          {envelope && envelope.notices.length > 0 ? (
            <div class="lookup__section">
              <h5>Notices from the gateway</h5>
              <ul class="notices">
                {envelope.notices.map((notice, index) => (
                  <li key={index}>{notice}</li>
                ))}
              </ul>
            </div>
          ) : null}

          {envelope && result ? (
            <div class="lookup__raw">
              <details onToggle={(event) => setRawOpen(event.currentTarget.open)}>
                <summary>
                  Full response as JSON <span class="muted">({formatBytes(result.envelopeBytes)})</span>
                </summary>
                {rawOpen ? <JsonView value={envelope} label={`Full response of ${call.tool}`} maxHeight={360} /> : null}
              </details>
              <CopyButton text={() => prettyJson(envelope)} what={`full JSON response of ${call.tool}`} compact />
            </div>
          ) : null}
        </div>
      </details>
    </li>
  );
}

function modelStep(config: AppConfig, turn: TurnState): string {
  if (turn.mode === "CACHED_REPLAY") {
    const when = turn.replay ? ` on ${formatUtc(turn.replay.captured_at_utc)}` : "";
    const why = turn.replay ? `, because ${replayReason(turn.replay.reason)}` : "";
    const how =
      turn.replay?.synthesis === "llm"
        ? "The text was written by a language model at that time."
        : "The text is a fixed summary built from the lookup results, without a language model.";
    return `No language model ran for this answer. It is a recording made${when}${why}. ${how}`;
  }
  const model = turn.model ?? config.llm.model;
  if (turn.mode === null) {
    return "The question is on its way to the gateway.";
  }
  return `${model ?? "A language model"} read the question and decided which records to look up. It is instructed to state only what those records say and to cite each one.`;
}

function checkStep(turn: TurnState): string {
  const citations = turn.citations;
  if (citations === null) {
    return isBusy(turn.phase)
      ? "This step runs once the answer is written. No text reaches the page before it."
      : "The check did not run, because the answer did not finish.";
  }
  const matched = citations.anchors.length;
  const problems = citations.unanchored.length + citations.removed.length;
  if (matched === 0 && problems === 0) {
    return "The answer cites no record, so there was nothing to check.";
  }
  const base = `Before any text reached the page, a checker compared each citation with the lookup results. ${matched} ${matched === 1 ? "citation matches" : "citations match"} a record.`;
  const dropped = [
    citations.removed.length > 0 ? `${citations.removed.length} ${citations.removed.length === 1 ? "statement" : "statements"}` : null,
    citations.unanchored.length > 0 ? `${citations.unanchored.length} ${citations.unanchored.length === 1 ? "reference" : "references"}` : null,
  ].filter(Boolean);
  return problems === 0 ? base : `${base} It took out ${dropped.join(" and ")} that no record supports.`;
}

function totals(turn: TurnState): string | null {
  const summary = turn.summary;
  if (summary === null) {
    return null;
  }
  const usage = summary.usage
    ? ` The language model read ${summary.usage.input_tokens.toLocaleString("en")} tokens and wrote ${summary.usage.output_tokens.toLocaleString("en")}.`
    : "";
  return `The whole turn took ${formatDuration(summary.totalMs)}.${usage}`;
}

interface UnderTheHoodProps {
  config: AppConfig;
  turn: TurnState;
  /** Number of read-only tools the gateway exposes, when the catalog has loaded. */
  catalogSize: number | null;
  selectedCallId: string | null;
  highlightedAnchor: string | null;
  /** Increments each time the page asks for a lookup to be brought into view. */
  revealToken: number;
  citedUrls: ReadonlyMap<string, string>;
  graphTarget: GraphTarget | null;
  graphRevealToken: number;
  onGraphTarget: (target: GraphTarget) => void;
}

export function UnderTheHood(props: UnderTheHoodProps): JSX.Element {
  const { config, turn, catalogSize, selectedCallId, highlightedAnchor, revealToken, citedUrls, graphTarget, graphRevealToken, onGraphTarget } = props;
  const list = useRef<HTMLOListElement>(null);

  useEffect(() => {
    if (revealToken === 0 || selectedCallId === null) {
      return;
    }
    const frame = requestAnimationFrame(() => {
      const item = list.current?.querySelector<HTMLElement>(`#call-${CSS.escape(selectedCallId)}`);
      if (item) {
        const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        item.scrollIntoView({ block: "center", behavior: reduceMotion ? "auto" : "smooth" });
        item.focus({ preventScroll: true });
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [revealToken, selectedCallId]);

  const calls = turn.toolCalls;
  const finished = calls.filter((call) => call.result !== null).length;
  const total = totals(turn);

  return (
    <section class="hood" aria-labelledby="hood-title">
      <h2 id="hood-title" class="hood__title">
        Under the hood
      </h2>
      <p class="hood__lead">How this answer was produced, in the order it happened.</p>

      <ol class="steps">
        <li class="step">
          <h3 class="step__title">A language model read the question</h3>
          <p>{modelStep(config, turn)}</p>
        </li>

        <li class="step">
          <h3 class="step__title">
            The gateway ran {calls.length} {calls.length === 1 ? "lookup" : "lookups"}
          </h3>
          <p aria-live="polite">
            The model cannot browse the web. It can only ask the gateway to run one of its
            {catalogSize !== null ? ` ${catalogSize}` : ""} read-only lookups (MCP tools) over ITU and IETF records.
            {calls.length === 0
              ? isBusy(turn.phase)
                ? " None has run yet."
                : " None ran for this question."
              : ` ${finished} of ${calls.length} finished. Open one to see what was asked and what came back.`}
          </p>
          {calls.length > 0 ? (
            <ol class="lookups" ref={list}>
              {calls.map((call) => (
                <Lookup
                  key={call.callId}
                  call={call}
                  phase={turn.phase}
                  selected={selectedCallId === call.callId}
                  highlightedAnchor={highlightedAnchor}
                  revealToken={revealToken}
                  graph={turn.graph}
                  citedUrls={citedUrls}
                  onGraphTarget={onGraphTarget}
                />
              ))}
            </ol>
          ) : null}
        </li>

        <li class="step">
          <h3 class="step__title">The gateway checked every citation</h3>
          <p>{checkStep(turn)}</p>
          {total ? (
            <p class="step__total">
              <CheckIcon size={14} />
              {total}
            </p>
          ) : null}
        </li>
      </ol>

      {turn.graph ? <ReferenceCheck graph={turn.graph} selected={graphTarget} revealToken={graphRevealToken} /> : null}
    </section>
  );
}
