/**
 * Footer with the non-affiliation statement and the corpus boundary (REQ-US-002, REQ-DC-010).
 * It contains no links.
 */

import type { JSX } from "preact";

import type { CorpusInfo } from "../api/types";
import { formatBand } from "../state/labels";

export const FOOTER_STATEMENT =
  "Unofficial independent proof of concept using public ITU and IETF data. Not affiliated with or endorsed by the International Telecommunication Union. Outputs are informational, not legal or regulatory advice.";

const GENERIC_BOUNDARY =
  "v1 corpus: Radio Regulations Article 5, 3300\u20133800 MHz, and a fixed set of public ITU-R and ITU-T Recommendations.";

/** `undefined` means the configuration is not loaded yet; `null` means the server has no corpus loaded. */
export function corpusBoundary(corpus: CorpusInfo | null | undefined): string {
  if (corpus === undefined) {
    return GENERIC_BOUNDARY;
  }
  if (corpus === null) {
    return `${GENERIC_BOUNDARY} The local corpus is not loaded on the server right now.`;
  }
  const band = formatBand(corpus.rr_slice.start_mhz, corpus.rr_slice.end_mhz);
  return `v1 corpus: Radio Regulations ${corpus.rr_edition}, Article 5, ${band} (${corpus.rr_footnotes} footnotes) and ${corpus.recommendations} public ITU-R and ITU-T Recommendations. Questions outside this slice get an explicit "not found", never invented text.`;
}

export function Footer({ corpus, version }: { corpus: CorpusInfo | null | undefined; version: string | null }): JSX.Element {
  return (
    <footer class="footer">
      <p class="footer__statement">{FOOTER_STATEMENT}</p>
      <p class="footer__scope">
        {corpusBoundary(corpus)}
        {version ? <span class="footer__version"> Version {version}.</span> : null}
      </p>
    </footer>
  );
}
