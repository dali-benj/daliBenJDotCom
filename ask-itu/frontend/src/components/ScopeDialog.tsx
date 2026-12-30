/**
 * "What it covers" dialog (REQ-US-002, LIM-01, LIM-02, LIM-05): what the offline corpus covers,
 * which public sources are used, and the non-affiliation statement.
 */

import type { JSX } from "preact";

import type { AppConfig } from "../api/types";
import { formatBand, formatUtc, LEGAL_NOTICE } from "../state/labels";
import { Dialog } from "./Dialog";
import { FOOTER_STATEMENT } from "./Footer";

interface ScopeDialogProps {
  open: boolean;
  config: AppConfig;
  onClose: () => void;
}

const SOURCES: readonly { name: string; detail: string }[] = [
  {
    name: "ITU Radio Regulations",
    detail: "Article 5 allocation tables and footnotes, read from the official PDF and stored as verbatim text with printed page labels.",
  },
  {
    name: "ITU-R and ITU-T Recommendations",
    detail: "Public PDFs. Their reference clauses give the citation graph; edition status comes from the ITU publication pages.",
  },
  {
    name: "ITU DataHub indicators",
    detail: "ICT indicator series by country, fetched live. If the ITU API does not answer, the World Bank Data360 copy of the same ITU dataset is used and labelled as such.",
  },
  {
    name: "IETF Datatracker",
    detail: "Liaison statements between IETF and ITU groups, fetched live from the public API.",
  },
];

export function ScopeDialog({ open, config, onClose }: ScopeDialogProps): JSX.Element {
  const corpus = config.corpus;
  return (
    <Dialog id="scope-dialog" title="What it covers" open={open} onClose={onClose}>
      <section aria-labelledby="scope-corpus">
        <h3 id="scope-corpus">Documents stored in the gateway</h3>
        {corpus ? (
          <dl class="prov prov--wide">
            <dt>Radio Regulations</dt>
            <dd>{corpus.rr_edition}, Article 5</dd>
            <dt>Frequency slice</dt>
            <dd>
              <span class="mono">{formatBand(corpus.rr_slice.start_mhz, corpus.rr_slice.end_mhz)}</span>, Regions 1, 2 and 3
            </dd>
            <dt>Footnotes</dt>
            <dd>{corpus.rr_footnotes} footnotes referenced by that slice, verbatim</dd>
            <dt>Recommendations</dt>
            <dd>{corpus.recommendations} public ITU-R and ITU-T Recommendations with their reference lists</dd>
            <dt>Publication status checked</dt>
            <dd>{formatUtc(corpus.status_checked_utc)}</dd>
            <dt>Corpus built</dt>
            <dd>{formatUtc(corpus.built_utc)}</dd>
          </dl>
        ) : (
          <p class="errorbox">
            The local corpus is not loaded on this server right now. Radio Regulations and standards tools answer
            with an explicit error until it is available. Live data tools are not affected.
          </p>
        )}
        <p>
          A question outside these documents gets an explicit "not found" that names what is covered. The gateway
          does not guess and does not write treaty text of its own.
        </p>
      </section>

      <section aria-labelledby="scope-sources">
        <h3 id="scope-sources">Data sources</h3>
        <ul class="sources">
          {SOURCES.map((source) => (
            <li key={source.name}>
              <strong>{source.name}.</strong> {source.detail}
            </li>
          ))}
        </ul>
        <p>Only public data is used. Member-only ITU documents are not part of the corpus.</p>
      </section>

      <section aria-labelledby="scope-status">
        <h3 id="scope-status">Status of this site</h3>
        <p>{FOOTER_STATEMENT}</p>
        <p>{LEGAL_NOTICE}</p>
        <p class="muted">
          {config.app.name}, version <span class="mono">{config.app.version}</span>.
        </p>
      </section>
    </Dialog>
  );
}
