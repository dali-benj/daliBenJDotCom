import { renderToString } from "preact-render-to-string";
import { describe, expect, it } from "vitest";

import { type Block, hideUnfinishedCitation, type Inline, parseInline, parseMarkdown } from "./parse";
import { Markdown } from "./render";

const html = (source: string): string =>
  renderToString(<Markdown source={source} renderCitation={(anchor) => <button data-anchor={anchor}>{anchor}</button>} />);

const text = (value: string): Inline => ({ type: "text", text: value });

describe("parseInline", () => {
  it("parses bold, italics, inline code and citations", () => {
    expect(parseInline("Kenya: **34.98 %** [[IT_NET_USER:KEN:2024]] in *2024*, code `IT_NET_USER`.")).toEqual([
      text("Kenya: "),
      { type: "strong", children: [text("34.98 %")] },
      text(" "),
      { type: "citation", anchor: "IT_NET_USER:KEN:2024" },
      text(" in "),
      { type: "em", children: [text("2024")] },
      text(", code "),
      { type: "code", text: "IT_NET_USER" },
      text("."),
    ]);
  });

  it("keeps anchors with spaces, arrows and section signs intact", () => {
    expect(parseInline("[[ITU-T Y.3102 -> ITU-T Y.3150 (2018)]] and [[ITU-T Y.3100 \u00A73.2.6]]")).toEqual([
      { type: "citation", anchor: "ITU-T Y.3102 -> ITU-T Y.3150 (2018)" },
      text(" and "),
      { type: "citation", anchor: "ITU-T Y.3100 \u00A73.2.6" },
    ]);
  });

  it("does not treat underscores inside identifiers or lone asterisks as emphasis", () => {
    expect(parseInline("IT_NET_USER and MOB_COV_5G")).toEqual([text("IT_NET_USER and MOB_COV_5G")]);
    expect(parseInline("3 * 4 * 5")).toEqual([text("3 * 4 * 5")]);
    expect(parseInline("an unclosed **bold")).toEqual([text("an unclosed **bold")]);
  });

  it("supports underscore emphasis, nested emphasis and escapes", () => {
    expect(parseInline("_assistive_ reading")).toEqual([{ type: "em", children: [text("assistive")] }, text(" reading")]);
    expect(parseInline("***both***")).toEqual([{ type: "strong", children: [{ type: "em", children: [text("both")] }] }]);
    expect(parseInline("**bold with *nested* part**")).toEqual([
      { type: "strong", children: [text("bold with "), { type: "em", children: [text("nested")] }, text(" part")] },
    ]);
    expect(parseInline("\\*not emphasis\\*")).toEqual([text("*not emphasis*")]);
  });

  it("leaves malformed citation markers as text", () => {
    expect(parseInline("[[]] [[unclosed and [single]")).toEqual([text("[[]] [[unclosed and [single]")]);
  });

  it("accepts anchors as long as the gateway's validator does (300 characters)", () => {
    const url = `https://data360api.worldbank.org/data360/data?DATABASE_ID=ITU_DH&INDICATOR=${"IT_NET_USER,".repeat(14)}&REF_AREA=KEN`;
    expect(url.length).toBeGreaterThan(160);
    expect(url.length).toBeLessThanOrEqual(300);
    expect(parseInline(`See [[${url}]].`)).toEqual([{ type: "text", text: "See " }, { type: "citation", anchor: url }, { type: "text", text: "." }]);
    expect(parseInline(`[[${"x".repeat(301)}]]`)).toEqual([{ type: "text", text: `[[${"x".repeat(301)}]]` }]);
  });

  it("parses links as data without deciding whether they are safe", () => {
    expect(parseInline("[Y.3100](https://www.itu.int/rec/T-REC-Y.3100)")).toEqual([
      { type: "link", text: "Y.3100", href: "https://www.itu.int/rec/T-REC-Y.3100" },
    ]);
  });
});

describe("parseMarkdown", () => {
  const types = (source: string): string[] => parseMarkdown(source).map((block: Block) => block.type);

  it("splits paragraphs on blank lines and joins wrapped lines", () => {
    expect(parseMarkdown("line one\nline two\n\nsecond")).toEqual([
      { type: "paragraph", children: [text("line one line two")] },
      { type: "paragraph", children: [text("second")] },
    ]);
  });

  it("parses headings, rules and fenced code", () => {
    expect(parseMarkdown("## Title ##\n\n---\n\n```json\n{\"a\": 1}\n```")).toEqual([
      { type: "heading", level: 2, children: [text("Title")] },
      { type: "rule" },
      { type: "code", text: '{"a": 1}' },
    ]);
    expect(types("#hashtag is a paragraph")).toEqual(["paragraph"]);
  });

  it("parses bullet and numbered lists with nesting and continuation lines", () => {
    const [bullets, numbered] = parseMarkdown("- one\n  continued\n- two\n  - nested a\n  - nested b\n\n3. three\n4. four");
    expect(bullets).toEqual({
      type: "list",
      ordered: false,
      start: 1,
      items: [
        { children: [text("one continued")], sublist: null },
        {
          children: [text("two")],
          sublist: {
            type: "list",
            ordered: false,
            start: 1,
            items: [
              { children: [text("nested a")], sublist: null },
              { children: [text("nested b")], sublist: null },
            ],
          },
        },
      ],
    });
    expect(numbered).toMatchObject({ type: "list", ordered: true, start: 3 });
  });

  it("parses tables with alignment and pads short rows", () => {
    const [table] = parseMarkdown("| Indicator | Kenya | Morocco |\n| :-- | --: | :-: |\n| Internet | 34.98 % | 91.2 % |\n| 5G | 14 % |");
    expect(table).toMatchObject({ type: "table", align: ["left", "right", "center"] });
    if (table?.type === "table") {
      expect(table.header).toEqual([[text("Indicator")], [text("Kenya")], [text("Morocco")]]);
      expect(table.rows).toEqual([
        [[text("Internet")], [text("34.98 %")], [text("91.2 %")]],
        [[text("5G")], [text("14 %")], []],
      ]);
    }
  });

  it("does not read a sentence with a pipe as a table", () => {
    expect(types("a | b\nnext line")).toEqual(["paragraph"]);
  });

  it("accepts CRLF line ends and an unterminated code fence", () => {
    expect(types("# A\r\n\r\ntext\r\n")).toEqual(["heading", "paragraph"]);
    expect(parseMarkdown("```\nstill streaming")).toEqual([{ type: "code", text: "still streaming" }]);
  });
});

describe("hideUnfinishedCitation", () => {
  it("hides a citation marker that is still being streamed", () => {
    expect(hideUnfinishedCitation("Kenya: 34.98 % [[IT_NET_US")).toBe("Kenya: 34.98 % ");
    expect(hideUnfinishedCitation("Kenya: 34.98 % [")).toBe("Kenya: 34.98 % ");
    expect(hideUnfinishedCitation("Kenya: 34.98 % [[")).toBe("Kenya: 34.98 % ");
  });

  it("leaves complete citations and ordinary text alone", () => {
    expect(hideUnfinishedCitation("done [[RR 5.430A]]")).toBe("done [[RR 5.430A]]");
    expect(hideUnfinishedCitation("done [[RR 5.430A]] and more")).toBe("done [[RR 5.430A]] and more");
    expect(hideUnfinishedCitation("[[broken\nnew paragraph")).toBe("[[broken\nnew paragraph");
  });
});

describe("Markdown rendering", () => {
  it("escapes HTML in model text instead of interpreting it", () => {
    const out = html('<script>alert("x")</script> and <img src=x onerror=alert(1)> **<b>bold</b>**');
    expect(out).not.toContain("<script");
    expect(out).not.toContain("<img");
    expect(out).not.toContain("<b>");
    expect(out).toContain("&lt;script>alert(&quot;x&quot;)&lt;/script>");
    expect(out).toContain("<strong>&lt;b>bold&lt;/b></strong>");
  });

  it("escapes HTML inside code, tables, lists, headings and citation anchors", () => {
    const out = html("# <h1>x</h1>\n\n- <i>li</i>\n\n| <u>a</u> |\n| --- |\n| `<s>` |\n\n```\n<script>1</script>\n```\n\n[[<svg onload=1>]]");
    expect(out).not.toMatch(/<(h1|i|u|s|script|svg)[ >]/);
    expect(out).toContain('data-anchor="&lt;svg onload=1>"');
  });

  it("renders citations through the supplied renderer", () => {
    expect(html("Kenya [[IT_NET_USER:KEN:2024]].")).toContain('<button data-anchor="IT_NET_USER:KEN:2024">IT_NET_USER:KEN:2024</button>');
  });

  it("links only official https sources and never the host site or script URLs", () => {
    const official = html("[Y.3100](https://www.itu.int/rec/T-REC-Y.3100)");
    expect(official).toContain('href="https://www.itu.int/rec/T-REC-Y.3100"');
    expect(official).toContain('rel="noopener noreferrer"');
    expect(official).toContain('target="_blank"');
    for (const source of ["[home](https://dalibenj.com/)", "[x](javascript:alert(1))", "[x](https://example.org/)", "[up](/portfolio/)"]) {
      expect(html(source)).not.toContain("<a ");
    }
  });

  it("starts answer headings at h3 and keeps their relative order", () => {
    expect(html("# One\n\n## Two\n\n### Three")).toMatch(/<h3>One<\/h3>.*<h4>Two<\/h4>.*<h5>Three<\/h5>/s);
    expect(html("### Only")).toContain("<h3>Only</h3>");
    expect(html("## A\n\n###### B")).toMatch(/<h3>A<\/h3>.*<h6>B<\/h6>/s);
  });

  it("renders lists, tables and numbered list start values", () => {
    const out = html("3. three\n4. four\n\n| A | B |\n| :-- | --: |\n| 1 | 2 |");
    expect(out).toContain('<ol start="3"><li>three</li><li>four</li></ol>');
    expect(out).toContain('<th scope="col" style="text-align:left;">A</th>');
    expect(out).toContain('<td style="text-align:right;">2</td>');
  });
});
