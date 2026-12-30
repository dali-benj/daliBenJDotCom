/**
 * The answer to one question (REQ-UI-002 item 1, REQ-FN-403, REQ-UI-006): the question as a title,
 * what the gateway is doing while it works, the answer with numbered citations, the result of the
 * citation check, errors, and the list of sources.
 */

import type { JSX } from "preact";

import type { AppConfig, HeroPrompt } from "../api/types";
import { hideUnfinishedCitation } from "../markdown/parse";
import { Markdown } from "../markdown/render";
import { type GraphTarget, resolveCitation } from "../state/citations";
import { formatDuration, formatUtc, formatWait, replayReason, toolAction } from "../state/labels";
import { isBusy, type TurnState } from "../state/reducer";
import type { Source } from "../state/sources";
import { CheckIcon, OctagonIcon, ReplayIcon, WarningIcon } from "./icons";
import { Sources } from "./Sources";

const REPLAY_REASON_CODES: readonly string[] = ["NO_API_KEY", "DAILY_BUDGET_EXHAUSTED", "PROVIDER_UNREACHABLE"];

export const REPLAY_NOTE = "This is a recorded answer.";

interface AnswerProps {
  config: AppConfig;
  turn: TurnState;
  /** The example that started this turn, if one did. */
  example: HeroPrompt | null;
  sources: readonly Source[];
  selectedAnchor: string | null;
  retryInS: number;
  hood: boolean;
  referenceTarget: (anchor: string) => GraphTarget | null;
  onCite: (anchor: string) => void;
  onShowLookup: (callId: string) => void;
  onShowReference: (target: GraphTarget) => void;
}

/** Says when the text was not written live, and why. Nothing is shown for a live answer. */
function ReplayNote({ config, turn }: { config: AppConfig; turn: TurnState }): JSX.Element | null {
  if (turn.mode !== "CACHED_REPLAY") {
    return null;
  }
  // The configuration was read at page load. The notice of this turn says why it was not live.
  const notice = turn.banners.find((banner) => banner.source === "LLM" && REPLAY_REASON_CODES.includes(banner.code));
  const reason = turn.replay?.reason ?? notice?.code ?? config.llm.reason;
  return (
    <p class="replay">
      <ReplayIcon size={15} />
      <span>
        <strong>{REPLAY_NOTE}</strong>
        {turn.replay ? ` It was captured on ${formatUtc(turn.replay.captured_at_utc)}.` : ""}
        {reason ? ` Live answers are off because ${replayReason(reason)}.` : ""}
      </span>
    </p>
  );
}

export function summaryLine(turn: TurnState): string {
  const lookups = turn.summary?.toolCalls ?? turn.toolCalls.length;
  const count = `${lookups} ${lookups === 1 ? "lookup" : "lookups"}`;
  switch (turn.phase) {
    case "done":
      return turn.summary ? `Answered from ${count} in ${formatDuration(turn.summary.totalMs)}.` : `Answered from ${count}.`;
    case "stopped":
      return "Stopped. The lookups that had finished are kept.";
    case "failed":
      return "The answer did not finish.";
    default:
      return "";
  }
}

/** While a turn runs: each lookup in plain words, as it starts and as it finishes. */
function Progress({ turn }: { turn: TurnState }): JSX.Element {
  const busy = isBusy(turn.phase);
  const running = turn.toolCalls.some((call) => call.result === null);
  const tail =
    turn.phase === "connecting"
      ? "Sending the question"
      : turn.toolCalls.length === 0
        ? "Reading the question"
        : running
          ? null
          : turn.answer
            ? null
            : "Reading the results and writing the answer";
  return (
    <div class="progress" role="status" aria-live="polite">
      {busy ? (
        <ul class="progress__list">
          {turn.toolCalls.map((call) => (
            <li key={call.callId} class={`progress__step${call.result ? " progress__step--done" : ""}`}>
              {call.result ? <CheckIcon size={14} /> : <span class="spinner" aria-hidden="true" />}
              {toolAction(call.tool)}
              <span class="visually-hidden">{call.result ? ", done" : ", in progress"}</span>
            </li>
          ))}
          {tail ? (
            <li class="progress__step">
              <span class="spinner" aria-hidden="true" />
              {tail}
            </li>
          ) : null}
        </ul>
      ) : null}
    </div>
  );
}

function CitationCheck({ turn }: { turn: TurnState }): JSX.Element | null {
  const citations = turn.citations;
  if (citations === null) {
    return null;
  }
  const matched = citations.anchors.length;
  const problems = citations.unanchored.length + citations.removed.length;
  if (problems === 0 && matched === 0) {
    return null; // nothing was cited: a notice from the gateway, or an answer that states no fact
  }
  if (problems === 0) {
    return (
      <p class="check check--ok">
        <CheckIcon size={15} />
        <span>
          Checked: {matched === 1 ? "the citation matches" : `all ${matched} citations match`} a record that the gateway
          looked up for this question.
        </span>
      </p>
    );
  }
  return (
    <div class="check check--warn">
      <p>
        <WarningIcon size={15} />
        <span>
          <strong>Part of the draft answer was removed.</strong> {matched} {matched === 1 ? "citation matches" : "citations match"}{" "}
          a looked-up record; {problems} {problems === 1 ? "part" : "parts"} of the draft did not, so the gateway took{" "}
          {problems === 1 ? "it" : "them"} out.
        </span>
      </p>
      {citations.removed.length > 0 ? (
        <>
          <p class="check__label">Statements removed because no record supports them:</p>
          <ul>
            {citations.removed.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </>
      ) : null}
      {citations.unanchored.length > 0 ? (
        <>
          <p class="check__label">References that match no record:</p>
          <ul>
            {citations.unanchored.map((item) => (
              <li key={item} class="mono">
                {item}
              </li>
            ))}
          </ul>
        </>
      ) : null}
    </div>
  );
}

export function Answer(props: AnswerProps): JSX.Element {
  const { config, turn, example, sources, selectedAnchor, retryInS, hood, referenceTarget, onCite, onShowLookup, onShowReference } = props;
  const busy = isBusy(turn.phase);
  const numbers = new Map(sources.map((source) => [source.anchor, source]));

  const renderCitation = (anchor: string): JSX.Element => {
    const source = numbers.get(anchor);
    if (source) {
      return (
        <button
          type="button"
          class={`cite${selectedAnchor === anchor ? " cite--selected" : ""}`}
          title={source.label}
          aria-label={`Source ${source.n}: ${source.label}`}
          onClick={() => onCite(anchor)}
        >
          {source.n}
        </button>
      );
    }
    const removed = resolveCitation(turn, anchor).status === "removed";
    return (
      <span class="cite cite--warn" title={`${anchor}: ${removed ? "removed by the citation check" : "no looked-up record carries this reference"}`}>
        <WarningIcon size={11} />
        <span class="visually-hidden">Unverified reference {anchor}</span>
      </span>
    );
  };

  const answer = busy ? hideUnfinishedCitation(turn.answer) : turn.answer;
  const retryNote = retryInS > 0 ? ` You can ask again in ${formatWait(retryInS)}.` : "";

  return (
    <article class="result" aria-labelledby="result-title">
      <header class="result__head">
        <h2 id="result-title" class="result__question">
          {example ? example.title : turn.prompt}
        </h2>
        {example ? <p class="result__asked">Asked as: {turn.prompt}</p> : null}
      </header>
      <ReplayNote config={config} turn={turn} />
      <Progress turn={turn} />
      {answer ? <Markdown source={answer} renderCitation={renderCitation} /> : null}
      {busy && answer ? <span class="caret" aria-hidden="true" /> : null}
      <CitationCheck turn={turn} />
      {turn.error ? (
        <div class="errorbox" role="alert">
          <OctagonIcon />
          <div>
            <p>
              <strong>{turn.error.message}</strong>
              {retryNote}
            </p>
            <p class="errorbox__code mono">{turn.error.code}</p>
          </div>
        </div>
      ) : null}
      <Sources
        sources={sources}
        selectedAnchor={selectedAnchor}
        hood={hood}
        referenceTarget={referenceTarget}
        onShowLookup={onShowLookup}
        onShowReference={onShowReference}
      />
    </article>
  );
}
