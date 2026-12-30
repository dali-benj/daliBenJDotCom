#!/usr/bin/env node
/**
 * WCAG 2.1 AA contrast check for the design tokens (REQ-US-004, REQ-DC-006, SAD VC-07.2).
 * Reads the colour values from src/styles/tokens.css, computes the contrast ratio of every
 * foreground/background pair the stylesheets use, prints a table and exits 1 if a pair is below
 * its threshold: 4.5:1 for text, 3:1 for large text and for user-interface components.
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const TOKENS_FILE = fileURLToPath(new URL("../src/styles/tokens.css", import.meta.url));
const TEXT = 4.5;
const UI = 3;

/** [foreground token, background token, threshold, where the pair is used] */
const PAIRS = [
  ["slate", "white", TEXT, "answer text, question box, dialogs, footer statement"],
  ["slate", "canvas", TEXT, "lead text and topic descriptions on the page background, step text"],
  ["slate", "surface-code", TEXT, "JSON punctuation, code in an answer, details of a citation"],
  ["slate", "amber-tint", TEXT, "warning banner, recorded-answer note, citation warning"],
  ["slate", "crimson-tint", TEXT, "error box and error banner text"],
  ["slate", "slate-tint", TEXT, "note of a lookup result"],
  ["slate", "blue-tint", TEXT, "selected source row, selected citation row"],
  ["navy", "white", TEXT, "headings, example questions, lookup names, secondary buttons"],
  ["navy", "canvas", TEXT, "headline, topic names, table headers, switch label"],
  ["navy", "blue-tint", TEXT, "citation number, active example, endpoint URL"],
  ["navy", "surface-code", TEXT, "JSON keys"],
  ["navy", "slate-tint", TEXT, "example question while the examples are disabled"],
  ["muted", "white", TEXT, "placeholder, help text, source details, footer"],
  ["muted", "canvas", TEXT, "section titles, summary line, tool name, hovered citation row"],
  ["muted", "surface-code", TEXT, "excerpt caption"],
  ["muted", "slate-tint", TEXT, "neutral pill, disabled button label, disabled example"],
  ["muted", "amber-tint", TEXT, "banner code, citation warning label"],
  ["muted", "crimson-tint", TEXT, "error code line"],
  ["muted", "blue-tint", TEXT, "details of a selected source or citation, active example"],
  ["white", "navy", TEXT, "unofficial badge, step number, selected citation number, highlighted record"],
  ["white", "blue-strong", TEXT, "primary button label"],
  ["white", "blue-strong-hover", TEXT, "primary button label on hover"],
  ["blue-strong", "white", TEXT, "links, quiet buttons, Details hint"],
  ["blue-strong", "canvas", TEXT, "links on the page background, Details hint on a hovered row"],
  ["blue-strong", "surface-code", TEXT, "JSON numbers, links inside record chips"],
  ["blue-strong", "blue-tint", TEXT, "link in a selected row"],
  ["blue-strong-hover", "white", TEXT, "link hover, example question on hover"],
  ["blue-strong-hover", "blue-tint", TEXT, "info pill"],
  ["emerald", "white", TEXT, "verdict text: up to date"],
  ["emerald", "canvas", TEXT, "verdict text on a hovered row"],
  ["emerald", "blue-tint", TEXT, "verdict text on a selected row"],
  ["emerald", "emerald-tint", TEXT, "good pill (Fetched live, Exact match, In Force)"],
  ["emerald", "surface-code", TEXT, "JSON strings"],
  ["amber", "white", TEXT, "verdict text: inconsistent edition"],
  ["amber", "canvas", TEXT, "verdict text on a hovered row"],
  ["amber", "blue-tint", TEXT, "verdict text on a selected row"],
  ["amber", "amber-tint", TEXT, "warn pill (Expired copy, Partial match), unverified reference mark"],
  ["amber", "surface-code", TEXT, "JSON literals"],
  ["crimson", "white", TEXT, "Stop button label, wait notice, verdict text: replaced edition"],
  ["crimson", "canvas", TEXT, "verdict text on a hovered row"],
  ["crimson", "blue-tint", TEXT, "verdict text on a selected row"],
  ["crimson", "crimson-tint", TEXT, "bad pill (Superseded, Lookup failed), Stop button hover"],
  ["border-control", "white", UI, "outline of buttons and examples, switch track, not-matched part of the tally bar"],
  ["border-control", "canvas", UI, "outline of the switch on the page background"],
  ["navy", "canvas", UI, "outline of the question box"],
  ["blue-strong", "white", UI, "focus ring, outline of a citation number"],
  ["blue-strong", "canvas", UI, "focus ring on the page background, switch when on"],
  ["white", "blue-strong", UI, "knob of the switch when on"],
  ["emerald", "white", UI, "up-to-date part of the tally bar, verdict mark, finished step"],
  ["amber", "white", UI, "inconsistent part of the tally bar, verdict mark"],
  ["crimson", "white", UI, "replaced part of the tally bar, verdict mark"],
  ["muted", "white", UI, "not-matched verdict mark, disclosure arrow"],
];

function readTokens() {
  const css = readFileSync(TOKENS_FILE, "utf-8");
  const tokens = new Map();
  for (const match of css.matchAll(/--([a-z0-9-]+):\s*(#[0-9a-f]{6})\b/gi)) {
    tokens.set(match[1], match[2].toLowerCase());
  }
  return tokens;
}

function luminance(hex) {
  const channel = (offset) => {
    const value = Number.parseInt(hex.slice(offset, offset + 2), 16) / 255;
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
}

function contrast(foreground, background) {
  const [lighter, darker] = [luminance(foreground), luminance(background)].sort((a, b) => b - a);
  return (lighter + 0.05) / (darker + 0.05);
}

const tokens = readTokens();
const rows = [];
let failures = 0;
for (const [fg, bg, threshold, usage] of PAIRS) {
  const fgHex = tokens.get(fg);
  const bgHex = tokens.get(bg);
  if (!fgHex || !bgHex) {
    console.error(`Unknown token in pair ${fg} on ${bg}`);
    failures += 1;
    continue;
  }
  // Round down to two decimals so a value just under the threshold is never reported as a pass.
  const ratio = Math.floor(contrast(fgHex, bgHex) * 100) / 100;
  const pass = ratio >= threshold;
  failures += pass ? 0 : 1;
  rows.push(`| ${fg} ${fgHex} | ${bg} ${bgHex} | ${ratio.toFixed(2)} | ${threshold === TEXT ? "4.5 text" : "3.0 UI"} | ${pass ? "pass" : "FAIL"} | ${usage} |`);
}

console.log("| Foreground | Background | Ratio | Minimum | Result | Used for |");
console.log("| :-- | :-- | --: | :-- | :-- | :-- |");
console.log(rows.join("\n"));
console.log(`\n${PAIRS.length} pairs checked, ${failures} below the WCAG 2.1 AA threshold.`);
process.exit(failures === 0 ? 0 : 1);
