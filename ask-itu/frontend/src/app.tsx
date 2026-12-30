/**
 * Application root (SAD VC-07.1): loads the configuration, runs chat turns over SSE and lays out one
 * column: the question box, the examples, the cited answer and, on request, how the answer was
 * produced (REQ-UI-001..006, REQ-US-001..004, REQ-CM-001).
 */

import type { JSX } from "preact";
import { useCallback, useEffect, useErrorBoundary, useMemo, useReducer, useRef, useState } from "preact/hooks";

import { ApiError, fetchConfig, fetchTools, streamChat } from "./api/client";
import type { AppConfig, HeroPrompt, ToolCatalog } from "./api/types";
import { Answer, summaryLine } from "./components/Answer";
import { AppBar } from "./components/AppBar";
import { AskBox } from "./components/AskBox";
import { Banners } from "./components/Banners";
import { ConnectDialog } from "./components/ConnectDialog";
import { Examples } from "./components/Examples";
import { Footer } from "./components/Footer";
import { Lead, Topics } from "./components/Intro";
import { ScopeDialog } from "./components/ScopeDialog";
import { sourceElementId } from "./components/Sources";
import { UnderTheHood } from "./components/UnderTheHood";
import { useCountdown } from "./hooks/useCountdown";
import { citedSourceUrls, type GraphTarget, graphTargetForAnchor } from "./state/citations";
import { initialTurnState, isBusy, turnReducer } from "./state/reducer";
import { createSessionId } from "./state/session";
import { sourcesOf } from "./state/sources";
import { DAILY_LIMIT_CODE } from "./state/labels";

type Boot = { status: "loading" } | { status: "ready"; config: AppConfig } | { status: "failed"; error: ApiError };
type DialogId = "connect" | "scope" | null;

const HOOD_KEY = "one-itu-under-the-hood";

function isAbort(cause: unknown): boolean {
  return cause instanceof DOMException && cause.name === "AbortError";
}

function toApiError(cause: unknown): ApiError {
  return cause instanceof ApiError
    ? cause
    : new ApiError("CLIENT_ERROR", "The page hit an unexpected problem while talking to the gateway.");
}

/** The choice to see the technical view is kept for the browser tab, so it survives the next question and a reload. */
function readHood(): boolean {
  try {
    return window.sessionStorage.getItem(HOOD_KEY) === "1";
  } catch {
    return false;
  }
}

function reveal(element: HTMLElement | null | undefined): void {
  if (element) {
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    element.scrollIntoView({ block: "nearest", behavior: reduceMotion ? "auto" : "smooth" });
    element.focus({ preventScroll: true });
  }
}

interface WorkspaceProps {
  config: AppConfig;
}

function Workspace({ config }: WorkspaceProps): JSX.Element {
  const [turn, dispatch] = useReducer(turnReducer, initialTurnState);
  const [catalog, setCatalog] = useState<ToolCatalog | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [dialog, setDialog] = useState<DialogId>(null);
  const [hood, setHood] = useState(readHood);
  const [selectedCallId, setSelectedCallId] = useState<string | null>(null);
  const [selectedAnchor, setSelectedAnchor] = useState<string | null>(null);
  const [lookupToken, setLookupToken] = useState(0);
  const [graphTarget, setGraphTarget] = useState<GraphTarget | null>(null);
  const [graphToken, setGraphToken] = useState(0);
  const [retryAt, setRetryAt] = useState<number | null>(null);
  const retryInS = useCountdown(retryAt);
  const sessionId = useRef(createSessionId());
  const controller = useRef<AbortController | null>(null);

  const loadCatalog = useCallback((signal?: AbortSignal): void => {
    setCatalogError(null);
    fetchTools(signal)
      .then(setCatalog)
      .catch((cause: unknown) => {
        if (!isAbort(cause)) {
          setCatalogError(toApiError(cause).message);
        }
      });
  }, []);

  useEffect(() => {
    const startup = new AbortController();
    loadCatalog(startup.signal);
    return () => {
      startup.abort();
      controller.current?.abort();
    };
  }, [loadCatalog]);

  const runTurn = useCallback(async (prompt: string, promptId: string | null): Promise<void> => {
    controller.current?.abort();
    const current = new AbortController();
    controller.current = current;
    setSelectedCallId(null);
    setSelectedAnchor(null);
    setGraphTarget(null);
    setRetryAt(null);
    dispatch({ type: "turn/started", prompt, promptId });
    try {
      const outcome = await streamChat(
        { prompt, prompt_id: promptId, session_id: sessionId.current, force_replay: false },
        (events) => dispatch({ type: "turn/events", events }),
        current.signal,
      );
      if (outcome === "interrupted") {
        dispatch({ type: "turn/interrupted" });
      }
    } catch (cause) {
      if (isAbort(cause)) {
        return;
      }
      const error = toApiError(cause);
      setRetryAt(error.retryAfterS !== null ? Date.now() + error.retryAfterS * 1000 : null);
      dispatch({ type: "turn/failed", code: error.code, message: error.message, retryAfterS: error.retryAfterS });
    }
  }, []);

  const stopTurn = useCallback((): void => {
    controller.current?.abort();
    dispatch({ type: "turn/stopped" });
  }, []);

  const toggleHood = (on: boolean): void => {
    setHood(on);
    try {
      window.sessionStorage.setItem(HOOD_KEY, on ? "1" : "0");
    } catch {
      // Storage can be blocked; the switch still works for this page view.
    }
  };

  const sources = useMemo(() => sourcesOf(turn), [turn.answer, turn.citations, turn.toolCalls, turn.graph]);
  const citedUrls = useMemo(() => citedSourceUrls(turn), [turn.citations]);

  // A number in the answer leads to its row in the list of sources.
  const cite = (anchor: string): void => {
    setSelectedAnchor(anchor);
    const source = sources.find((candidate) => candidate.anchor === anchor);
    if (source) {
      reveal(document.getElementById(sourceElementId(source.n)));
    }
  };

  // From a source row to the lookup that returned the record. Only offered while the technical view is open.
  const showLookup = (callId: string): void => {
    setSelectedCallId(callId);
    setLookupToken((token) => token + 1);
  };

  const showReference = (target: GraphTarget): void => {
    setGraphTarget(target);
    setGraphToken((token) => token + 1);
  };

  const busy = isBusy(turn.phase);
  const asked = turn.phase !== "idle";
  const example = turn.promptId ? (config.hero_prompts.find((prompt) => prompt.id === turn.promptId) ?? null) : null;

  return (
    <>
      <AppBar onConnect={() => setDialog("connect")} onScope={() => setDialog("scope")} />

      <main id="main" class={`page${asked ? " page--asked" : ""}`} tabIndex={-1}>
        {asked ? null : <Lead />}
        <AskBox
          config={config}
          busy={busy}
          asked={asked}
          retryInS={retryInS}
          dailyLimit={turn.error?.code === DAILY_LIMIT_CODE}
          onAsk={(prompt) => void runTurn(prompt, null)}
          onStop={stopTurn}
        />
        <Examples
          prompts={config.hero_prompts}
          disabled={busy || retryInS > 0}
          activePromptId={asked ? turn.promptId : null}
          compact={asked}
          onRun={(prompt: HeroPrompt) => void runTurn(prompt.prompt, prompt.id)}
        />

        <Banners banners={turn.banners} onDismiss={(id) => dispatch({ type: "banner/dismissed", id })} />

        {asked ? (
          <>
            <Answer
              config={config}
              turn={turn}
              example={example}
              sources={sources}
              selectedAnchor={selectedAnchor}
              retryInS={retryInS}
              hood={hood}
              referenceTarget={(anchor) => graphTargetForAnchor(anchor, turn.graph)}
              onCite={cite}
              onShowLookup={showLookup}
              onShowReference={showReference}
            />
            <div class="hoodbar">
              <p class="hoodbar__summary">{summaryLine(turn)}</p>
              <label class="switch">
                <input type="checkbox" role="switch" checked={hood} onChange={(event) => toggleHood(event.currentTarget.checked)} />
                <span class="switch__track" aria-hidden="true" />
                <span class="switch__label">Show what happened under the hood</span>
              </label>
            </div>
            {hood ? (
              <UnderTheHood
                config={config}
                turn={turn}
                catalogSize={catalog ? catalog.tools.length : null}
                selectedCallId={selectedCallId}
                highlightedAnchor={selectedAnchor}
                revealToken={lookupToken}
                citedUrls={citedUrls}
                graphTarget={graphTarget}
                graphRevealToken={graphToken}
                onGraphTarget={showReference}
              />
            ) : null}
          </>
        ) : (
          <Topics corpus={config.corpus} />
        )}
      </main>

      <Footer corpus={config.corpus} version={config.app.version} />

      <ConnectDialog
        open={dialog === "connect"}
        config={config}
        catalog={catalog}
        catalogError={catalogError}
        onRetryCatalog={() => loadCatalog()}
        onClose={() => setDialog(null)}
      />
      <ScopeDialog open={dialog === "scope"} config={config} onClose={() => setDialog(null)} />
    </>
  );
}

interface BootScreenProps {
  title: string;
  message: string;
  detail?: string;
  actionLabel?: string;
  onAction?: () => void;
  busy?: boolean;
}

/** Shown while the configuration loads and when it cannot be loaded, so the page is never blank (REQ-UI-006). */
function BootScreen({ title, message, detail, actionLabel, onAction, busy = false }: BootScreenProps): JSX.Element {
  return (
    <>
      <AppBar />
      <main id="main" class="bootscreen" tabIndex={-1}>
        <h2>{title}</h2>
        <p role={busy ? "status" : "alert"}>
          {busy ? <span class="spinner" aria-hidden="true" /> : null} {message}
        </p>
        {detail ? <p class="muted mono">{detail}</p> : null}
        {actionLabel && onAction ? (
          <button type="button" class="btn btn--primary" onClick={onAction}>
            {actionLabel}
          </button>
        ) : null}
      </main>
      <Footer corpus={undefined} version={null} />
    </>
  );
}

export function App(): JSX.Element {
  const [boot, setBoot] = useState<Boot>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);
  const [crash, resetCrash] = useErrorBoundary();

  useEffect(() => {
    const startup = new AbortController();
    setBoot({ status: "loading" });
    fetchConfig(startup.signal)
      .then((config) => setBoot({ status: "ready", config }))
      .catch((cause: unknown) => {
        if (!isAbort(cause)) {
          setBoot({ status: "failed", error: toApiError(cause) });
        }
      });
    return () => startup.abort();
  }, [attempt]);

  let content: JSX.Element;
  if (crash) {
    content = (
      <BootScreen
        title="The page hit an unexpected problem"
        message="Nothing was sent or changed. Reload the page to continue."
        actionLabel="Reload the page"
        onAction={resetCrash}
      />
    );
  } else if (boot.status === "ready") {
    content = <Workspace config={boot.config} />;
  } else if (boot.status === "failed") {
    const wait = boot.error.retryAfterS !== null ? ` Retry in ${boot.error.retryAfterS} s.` : "";
    content = (
      <BootScreen
        title="The page could not reach the gateway"
        message={`${boot.error.message}${wait}`}
        detail={boot.error.code}
        actionLabel="Retry"
        onAction={() => setAttempt((count) => count + 1)}
      />
    );
  } else {
    content = <BootScreen title="Starting" message="Connecting to the gateway." busy />;
  }

  return (
    <div class="app">
      <a class="skip-link" href="#main">
        Skip to main content
      </a>
      {content}
    </div>
  );
}
