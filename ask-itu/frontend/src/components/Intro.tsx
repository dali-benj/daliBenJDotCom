/**
 * What a first-time visitor reads: what the page is for, and the kinds of question it answers,
 * in words that need no background in telecom or AI (REQ-US-001, REQ-US-002).
 */

import type { JSX } from "preact";

import type { CorpusInfo } from "../api/types";
import { formatBand } from "../state/labels";

export const HEADLINE = "Ask a question about the world\u2019s telecom rules and data";

export function Lead(): JSX.Element {
  return (
    <div class="lead">
      <h2 class="lead__headline">{HEADLINE}</h2>
      <p class="lead__text">
        The answer is written from public records of the ITU, the United Nations agency for telecommunications. Every
        fact in it links to the record it came from.
      </p>
    </div>
  );
}

export function Topics({ corpus }: { corpus: CorpusInfo | null }): JSX.Element {
  const band = corpus ? formatBand(corpus.rr_slice.start_mhz, corpus.rr_slice.end_mhz) : "3300\u20133800 MHz";
  const standards = corpus ? `${corpus.recommendations} ITU standards` : "a fixed set of ITU standards";
  return (
    <section class="topics" aria-labelledby="topics-title">
      <h2 id="topics-title" class="topics__title">
        What you can ask about
      </h2>
      <dl class="topics__list">
        <div>
          <dt>Radio frequencies</dt>
          <dd>
            Which services, such as mobile networks or satellites, may use a frequency band, and on what conditions. Covers{" "}
            {band} of the international Radio Regulations, a band widely used for 5G.
          </dd>
        </div>
        <div>
          <dt>Countries</dt>
          <dd>
            How many people use the internet, how much of a country a mobile network covers, and other connectivity
            statistics that the ITU publishes for each country.
          </dd>
        </div>
        <div>
          <dt>Standards</dt>
          <dd>
            Which documents a telecom standard relies on, and whether one of them has since been replaced by a newer
            edition. Covers {standards} on mobile networks, mostly 5G.
          </dd>
        </div>
        <div>
          <dt>ITU and the IETF</dt>
          <dd>
            The formal messages that ITU groups and the IETF, the body that writes internet standards, send each other,
            and which of them ask for action.
          </dd>
        </div>
      </dl>
      <p class="topics__limit">A question outside these areas gets a plain "not available here", never a guess.</p>
    </section>
  );
}
