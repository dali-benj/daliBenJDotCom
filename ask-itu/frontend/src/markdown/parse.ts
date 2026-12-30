/**
 * Parser for the Markdown subset the synthesis model is asked to use (REQ-UI-002 pane 1, REQ-FN-403):
 * headings, paragraphs, bold, italics, inline code, links, bullet and numbered lists (nested),
 * tables, fenced code, rules, and inline citations written [[anchor]].
 *
 * The output is a plain data tree. Model text never becomes markup: the renderer turns
 * the tree into virtual DOM text nodes, so HTML in the input is displayed, not interpreted.
 */

export type Inline =
  | { type: "text"; text: string }
  | { type: "strong"; children: Inline[] }
  | { type: "em"; children: Inline[] }
  | { type: "code"; text: string }
  | { type: "link"; text: string; href: string }
  | { type: "citation"; anchor: string };

export interface ListItem {
  children: Inline[];
  sublist: ListBlock | null;
}

export interface ListBlock {
  type: "list";
  ordered: boolean;
  start: number;
  items: ListItem[];
}

export type Align = "left" | "center" | "right" | null;

export type Block =
  | { type: "heading"; level: number; children: Inline[] }
  | { type: "paragraph"; children: Inline[] }
  | ListBlock
  | { type: "table"; align: Align[]; header: Inline[][]; rows: Inline[][][] }
  | { type: "code"; text: string }
  | { type: "rule" };

/** Same bound as the gateway's citation validator, so every anchor it accepts renders as a chip. */
const MAX_ANCHOR_CHARS = 300;
const CITATION = new RegExp(`^\\[\\[([^\\[\\]\\n]{1,${MAX_ANCHOR_CHARS}})\\]\\]`);
const LINK = /^\[([^[\]\n]{1,200})\]\(([^()\s]{1,500})\)/;
const ESCAPABLE = "\\`*_[]()#+-.!|<>";

function isWordChar(char: string | undefined): boolean {
  return char !== undefined && /[\p{L}\p{N}]/u.test(char);
}

function isSpace(char: string | undefined): boolean {
  return char === undefined || /\s/.test(char);
}

/** Finds the closing delimiter of an emphasis run that opened at `from - delimiter.length`. */
function findClosing(text: string, delimiter: string, from: number): number {
  let index = text.indexOf(delimiter, from);
  while (index !== -1) {
    const before = text[index - 1];
    const after = text[index + delimiter.length];
    const escaped = before === "\\";
    const flanksText = !isSpace(before);
    const underscoreInsideWord = delimiter[0] === "_" && isWordChar(after);
    const partOfLongerRun = delimiter.length === 1 && (before === delimiter || after === delimiter);
    if (index > from && !escaped && flanksText && !underscoreInsideWord && !partOfLongerRun) {
      // In "***both***" the strong run closes on the last two markers, leaving "*both*" inside.
      return delimiter.length === 2 && after === delimiter[0] ? index + 1 : index;
    }
    index = text.indexOf(delimiter, index + 1);
  }
  return -1;
}

function canOpenEmphasis(text: string, at: number, delimiter: string): boolean {
  const before = text[at - 1];
  const after = text[at + delimiter.length];
  if (isSpace(after)) {
    return false;
  }
  // "IT_NET_USER" and "snake_case" are identifiers, not emphasis.
  return delimiter[0] !== "_" || !isWordChar(before);
}

export function parseInline(text: string): Inline[] {
  const nodes: Inline[] = [];
  let plain = "";
  const flush = (): void => {
    if (plain !== "") {
      nodes.push({ type: "text", text: plain });
      plain = "";
    }
  };

  let i = 0;
  while (i < text.length) {
    const char = text[i] as string;
    const rest = text.slice(i);

    if (char === "\\" && i + 1 < text.length && ESCAPABLE.includes(text[i + 1] as string)) {
      plain += text[i + 1];
      i += 2;
      continue;
    }
    if (char === "[") {
      const citation = CITATION.exec(rest);
      if (citation) {
        flush();
        nodes.push({ type: "citation", anchor: (citation[1] as string).trim() });
        i += citation[0].length;
        continue;
      }
      const link = LINK.exec(rest);
      if (link) {
        flush();
        nodes.push({ type: "link", text: link[1] as string, href: link[2] as string });
        i += link[0].length;
        continue;
      }
    }
    if (char === "`") {
      const close = text.indexOf("`", i + 1);
      if (close > i + 1) {
        flush();
        nodes.push({ type: "code", text: text.slice(i + 1, close) });
        i = close + 1;
        continue;
      }
    }
    if (char === "*" || char === "_") {
      const double = char + char;
      const delimiter = rest.startsWith(double) ? double : char;
      if (canOpenEmphasis(text, i, delimiter)) {
        const close = findClosing(text, delimiter, i + delimiter.length);
        if (close !== -1) {
          flush();
          const children = parseInline(text.slice(i + delimiter.length, close));
          nodes.push(delimiter.length === 2 ? { type: "strong", children } : { type: "em", children });
          i = close + delimiter.length;
          continue;
        }
      }
      plain += delimiter;
      i += delimiter.length;
      continue;
    }
    plain += char;
    i += 1;
  }
  flush();
  return nodes;
}

const HEADING = /^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const RULE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
const FENCE = /^ {0,3}(```+|~~~+)/;
const LIST_ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const TABLE_DIVIDER = /^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$/;

function splitRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  const cells: string[] = [];
  let cell = "";
  for (let i = 0; i < trimmed.length; i += 1) {
    const char = trimmed[i] as string;
    if (char === "\\" && trimmed[i + 1] === "|") {
      cell += "|";
      i += 1;
    } else if (char === "|") {
      cells.push(cell.trim());
      cell = "";
    } else {
      cell += char;
    }
  }
  cells.push(cell.trim());
  return cells;
}

function columnAlign(divider: string): Align {
  const left = divider.startsWith(":");
  const right = divider.endsWith(":");
  if (left && right) {
    return "center";
  }
  return right ? "right" : left ? "left" : null;
}

interface ListLine {
  indent: number;
  ordered: boolean;
  start: number;
  text: string;
}

function readListLine(line: string): ListLine | null {
  const match = LIST_ITEM.exec(line);
  if (!match) {
    return null;
  }
  const marker = match[2] as string;
  const ordered = /\d/.test(marker);
  return {
    indent: (match[1] as string).replace(/\t/g, "    ").length,
    ordered,
    start: ordered ? Number.parseInt(marker, 10) : 1,
    text: match[3] as string,
  };
}

/** Builds a nested list from consecutive list lines; deeper indentation opens a sublist of the previous item. */
function buildList(lines: readonly ListLine[], from: number, indent: number): { list: ListBlock; next: number } {
  const first = lines[from] as ListLine;
  const list: ListBlock = { type: "list", ordered: first.ordered, start: first.start, items: [] };
  let index = from;
  while (index < lines.length) {
    const line = lines[index] as ListLine;
    if (line.indent < indent) {
      break;
    }
    const last = list.items[list.items.length - 1];
    if (line.indent >= indent + 2 && last) {
      const nested = buildList(lines, index, line.indent);
      last.sublist = nested.list;
      index = nested.next;
      continue;
    }
    list.items.push({ children: parseInline(line.text), sublist: null });
    index += 1;
  }
  return { list, next: index };
}

export function parseMarkdown(source: string): Block[] {
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  const blocks: Block[] = [];
  let paragraph: string[] = [];
  const flushParagraph = (): void => {
    if (paragraph.length > 0) {
      blocks.push({ type: "paragraph", children: parseInline(paragraph.join(" ")) });
      paragraph = [];
    }
  };

  let i = 0;
  while (i < lines.length) {
    const line = lines[i] as string;

    if (line.trim() === "") {
      flushParagraph();
      i += 1;
      continue;
    }

    const fence = FENCE.exec(line);
    if (fence) {
      flushParagraph();
      const marker = (fence[1] as string).slice(0, 3);
      const body: string[] = [];
      i += 1;
      while (i < lines.length && !(lines[i] as string).trimStart().startsWith(marker)) {
        body.push(lines[i] as string);
        i += 1;
      }
      blocks.push({ type: "code", text: body.join("\n") });
      i += 1;
      continue;
    }

    const heading = HEADING.exec(line);
    if (heading) {
      flushParagraph();
      blocks.push({ type: "heading", level: (heading[1] as string).length, children: parseInline(heading[2] as string) });
      i += 1;
      continue;
    }

    if (RULE.test(line)) {
      flushParagraph();
      blocks.push({ type: "rule" });
      i += 1;
      continue;
    }

    const next = lines[i + 1];
    if (line.includes("|") && next !== undefined && next.includes("|") && TABLE_DIVIDER.test(next)) {
      flushParagraph();
      const header = splitRow(line);
      const align = splitRow(next).map(columnAlign);
      const rows: Inline[][][] = [];
      i += 2;
      while (i < lines.length && (lines[i] as string).includes("|") && (lines[i] as string).trim() !== "") {
        const cells = splitRow(lines[i] as string);
        rows.push(header.map((_, column) => parseInline(cells[column] ?? "")));
        i += 1;
      }
      blocks.push({ type: "table", align: header.map((_, column) => align[column] ?? null), header: header.map(parseInline), rows });
      continue;
    }

    const firstItem = readListLine(line);
    if (firstItem) {
      flushParagraph();
      const listLines: ListLine[] = [];
      while (i < lines.length) {
        const current = lines[i] as string;
        const item = readListLine(current);
        if (item) {
          listLines.push(item);
        } else if (current.trim() !== "" && /^\s+/.test(current) && listLines.length > 0) {
          // Indented continuation of the previous item.
          const previous = listLines[listLines.length - 1] as ListLine;
          previous.text = `${previous.text} ${current.trim()}`;
        } else {
          break;
        }
        i += 1;
      }
      blocks.push(buildList(listLines, 0, firstItem.indent).list);
      continue;
    }

    paragraph.push(line.trim());
    i += 1;
  }
  flushParagraph();
  return blocks;
}

/**
 * While tokens are still arriving the text can end inside a citation marker ("... [[IT_NET").
 * Hides that unfinished tail so a half-written anchor is never shown as plain brackets.
 */
export function hideUnfinishedCitation(text: string): string {
  const open = text.lastIndexOf("[[");
  if (open !== -1) {
    const tail = text.slice(open);
    if (!tail.includes("]]") && !tail.includes("\n") && tail.length <= MAX_ANCHOR_CHARS + 2) {
      return text.slice(0, open);
    }
  }
  return text.endsWith("[") ? text.slice(0, -1) : text;
}
