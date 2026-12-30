#!/usr/bin/env node
/**
 * Checks the production build in dist/ against the containment rules
 * (REQ-UI-001, REQ-CM-001, REQ-DC-009, REQ-DC-010, SAD VC-07.3) and the Content-Security-Policy:
 *   1. no reference to the host site outside /portfolio/ask-itu
 *   2. no plain-http URL and no third-party host (fonts, scripts, styles are all self-hosted)
 *   3. every URL in index.html and in CSS stays under the base path
 *   4. no inline script, no inline event handler, no eval
 *   5. the page title and description say that the site is unofficial
 * It also reports the gzipped size of JS and CSS against the 250 KB budget (REQ-PF-004).
 * Run after `npm run build`. Exits 1 on any violation.
 */

import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { extname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const DIST = fileURLToPath(new URL("../dist/", import.meta.url));
const BASE = `/${(process.env.VITE_BASE_PATH ?? "/portfolio/ask-itu/").replace(/^\/+|\/+$/g, "")}/`.replace("//", "/");
const HOST_SITE = "dalibenj.com";
const ALLOWED_PATH = "/portfolio/ask-itu";
const TEXT_EXTENSIONS = new Set([".html", ".js", ".css", ".svg", ".json", ".txt", ".map", ".webmanifest"]);
const BUDGET_BYTES = 250 * 1024;

/** XML namespace identifiers. They are names, never fetched, and are the only http:// strings allowed. */
const NAMESPACE_IDENTIFIER = /^http:\/\/www\.w3\.org\/(1999\/xhtml|1999\/xlink|2000\/svg|2000\/xmlns\/|XML\/1998\/namespace|1998\/Math\/MathML)/;
/** Hosts that may appear in the bundle as text. None of them is contacted by the page itself. */
const ALLOWED_HOSTS = new Set(["www.w3.org"]);

const violations = [];
const fail = (file, message) => violations.push(`${file}: ${message}`);

function listFiles(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    return entry.isDirectory() ? listFiles(path) : [path];
  });
}

function excerpt(text, index) {
  return text.slice(Math.max(0, index - 40), index + 80).replace(/\s+/g, " ");
}

function checkHostSite(file, text) {
  for (const match of text.matchAll(new RegExp(HOST_SITE.replace(".", "\\."), "gi"))) {
    const after = text.slice(match.index + HOST_SITE.length, match.index + HOST_SITE.length + ALLOWED_PATH.length);
    if (after !== ALLOWED_PATH) {
      fail(file, `reference to ${HOST_SITE} outside ${ALLOWED_PATH}: "${excerpt(text, match.index)}"`);
    }
  }
}

function checkUrls(file, text) {
  for (const match of text.matchAll(/\bhttp:\/\/[^\s"'`)<>\\]*/g)) {
    if (!NAMESPACE_IDENTIFIER.test(match[0])) {
      fail(file, `plain-http URL: "${match[0]}"`);
    }
  }
  for (const match of text.matchAll(/\bhttps?:\/\/([a-z0-9.-]+\.[a-z]{2,})/gi)) {
    const host = match[1].toLowerCase();
    if (!ALLOWED_HOSTS.has(host) && !(host === HOST_SITE || host.endsWith(`.${HOST_SITE}`))) {
      fail(file, `third-party host "${host}": "${excerpt(text, match.index)}"`);
    }
  }
}

function underBase(url) {
  return url.startsWith(BASE) || url.startsWith("#") || url.startsWith("data:");
}

function checkHtml(file, html) {
  for (const match of html.matchAll(/\s(?:src|href)\s*=\s*["']([^"']*)["']/gi)) {
    if (!underBase(match[1])) {
      fail(file, `URL outside the base path ${BASE}: "${match[1]}"`);
    }
  }
  for (const match of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)) {
    if (!/\ssrc\s*=/.test(match[1]) || match[2].trim() !== "") {
      fail(file, "inline script (forbidden by script-src 'self')");
    }
  }
  if (/\son[a-z]+\s*=/i.test(html.replace(/<noscript[\s\S]*?<\/noscript>/gi, ""))) {
    fail(file, "inline event handler attribute");
  }
  const title = /<title>([\s\S]*?)<\/title>/i.exec(html)?.[1] ?? "";
  const description = /<meta\s+name="description"\s+content="([^"]*)"/i.exec(html.replace(/\s+/g, " "))?.[1] ?? "";
  if (!/unofficial/i.test(title)) {
    fail(file, `<title> does not say the site is unofficial: "${title}"`);
  }
  if (!/unofficial/i.test(description) || !/not affiliated/i.test(description)) {
    fail(file, "meta description does not state the unofficial, non-affiliated status");
  }
}

function checkCss(file, css) {
  for (const match of css.matchAll(/url\(\s*["']?([^"')]+)["']?\s*\)/gi)) {
    const url = match[1];
    const relativeUrl = !/^([a-z][a-z0-9+.-]*:|\/)/i.test(url);
    if (!relativeUrl && !underBase(url)) {
      fail(file, `CSS url() outside the base path: "${url}"`);
    }
  }
  if (/@import\s+(url\()?["']?(https?:)?\/\//i.test(css)) {
    fail(file, "remote @import");
  }
}

function checkJs(file, js) {
  if (/\beval\s*\(|\bnew\s+Function\s*\(/.test(js)) {
    fail(file, "eval or new Function (forbidden by script-src 'self')");
  }
}

if (!existsSync(join(DIST, "index.html"))) {
  console.error("dist/index.html not found. Run `npm run build` first.");
  process.exit(1);
}

const sizes = { code: 0, fonts: 0, other: 0 };
const files = listFiles(DIST);
for (const path of files) {
  const file = relative(DIST, path);
  const extension = extname(path).toLowerCase();
  const bytes = readFileSync(path);
  if (extension === ".js" || extension === ".css") {
    sizes.code += gzipSync(bytes).length;
  } else if (extension === ".woff2" || extension === ".woff") {
    sizes.fonts += statSync(path).size;
  } else {
    sizes.other += statSync(path).size;
  }
  if (!TEXT_EXTENSIONS.has(extension)) {
    continue;
  }
  const text = bytes.toString("utf-8");
  checkHostSite(file, text);
  checkUrls(file, text);
  if (extension === ".html") {
    checkHtml(file, text);
  } else if (extension === ".css") {
    checkCss(file, text);
  } else if (extension === ".js") {
    checkJs(file, text);
  }
}

if (sizes.code > BUDGET_BYTES) {
  fail("dist", `JS and CSS are ${(sizes.code / 1024).toFixed(1)} KB gzipped, over the 250 KB budget`);
}

const kb = (bytes) => `${(bytes / 1024).toFixed(1)} KB`;
console.log(`Checked ${files.length} files in dist/ with base path ${BASE}`);
console.log(`JS + CSS gzipped: ${kb(sizes.code)} (budget 250 KB). Fonts (woff2, all subsets on disk): ${kb(sizes.fonts)}. Other: ${kb(sizes.other)}.`);
if (violations.length > 0) {
  console.error(`\n${violations.length} violation(s):`);
  for (const violation of violations) {
    console.error(`  - ${violation}`);
  }
  process.exit(1);
}
console.log("No forbidden reference found.");
