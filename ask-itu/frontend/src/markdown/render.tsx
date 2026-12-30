/**
 * Renders the parsed Markdown tree as Preact elements (REQ-UI-002 pane 1).
 * Text is passed as text nodes only: no innerHTML, so model output cannot inject markup or script.
 */

import type { ComponentChildren, CSSProperties, JSX } from "preact";

import { safeExternalUrl } from "../api/urls";
import { ExternalIcon } from "../components/icons";
import { type Align, type Block, type Inline, type ListBlock, parseMarkdown } from "./parse";

export type CitationRenderer = (anchor: string) => ComponentChildren;

/** Pane titles are h2, so answer headings start at h3 whatever level the model chose. */
const FIRST_HEADING_LEVEL = 3;

function renderInline(nodes: readonly Inline[], renderCitation: CitationRenderer): ComponentChildren {
  return nodes.map((node, index) => {
    switch (node.type) {
      case "text":
        return node.text;
      case "strong":
        return <strong key={index}>{renderInline(node.children, renderCitation)}</strong>;
      case "em":
        return <em key={index}>{renderInline(node.children, renderCitation)}</em>;
      case "code":
        return <code key={index}>{node.text}</code>;
      case "citation":
        return <span key={index}>{renderCitation(node.anchor)}</span>;
      case "link": {
        // Only official source hosts become links (REQ-DC-010); anything else stays plain text.
        const href = safeExternalUrl(node.href);
        return href ? (
          <a key={index} href={href} target="_blank" rel="noopener noreferrer">
            {node.text}
            <ExternalIcon size={12} />
          </a>
        ) : (
          node.text
        );
      }
    }
  });
}

function renderList(list: ListBlock, renderCitation: CitationRenderer, key?: number): JSX.Element {
  const items = list.items.map((item, index) => (
    <li key={index}>
      {renderInline(item.children, renderCitation)}
      {item.sublist ? renderList(item.sublist, renderCitation) : null}
    </li>
  ));
  return list.ordered ? (
    <ol key={key} start={list.start}>
      {items}
    </ol>
  ) : (
    <ul key={key}>{items}</ul>
  );
}

function alignStyle(align: Align): CSSProperties | undefined {
  return align ? { textAlign: align } : undefined;
}

function headingOffset(blocks: readonly Block[]): number {
  const levels = blocks.flatMap((block) => (block.type === "heading" ? [block.level] : []));
  return levels.length === 0 ? 0 : FIRST_HEADING_LEVEL - Math.min(...levels);
}

function renderBlock(block: Block, key: number, offset: number, renderCitation: CitationRenderer): JSX.Element {
  switch (block.type) {
    case "heading": {
      const level = Math.min(6, Math.max(FIRST_HEADING_LEVEL, block.level + offset));
      const Tag = `h${level}` as "h3" | "h4" | "h5" | "h6";
      return <Tag key={key}>{renderInline(block.children, renderCitation)}</Tag>;
    }
    case "paragraph":
      return <p key={key}>{renderInline(block.children, renderCitation)}</p>;
    case "list":
      return renderList(block, renderCitation, key);
    case "code":
      return (
        <pre key={key} class="md-code" tabIndex={0}>
          <code>{block.text}</code>
        </pre>
      );
    case "rule":
      return <hr key={key} />;
    case "table":
      return (
        <div key={key} class="md-table" tabIndex={0} role="group" aria-label="Table in the answer">
          <table>
            <thead>
              <tr>
                {block.header.map((cell, column) => (
                  <th key={column} scope="col" style={alignStyle(block.align[column] ?? null)}>
                    {renderInline(cell, renderCitation)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {block.rows.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {row.map((cell, column) => (
                    <td key={column} style={alignStyle(block.align[column] ?? null)}>
                      {renderInline(cell, renderCitation)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
  }
}

export interface MarkdownProps {
  source: string;
  renderCitation: CitationRenderer;
}

export function Markdown({ source, renderCitation }: MarkdownProps): JSX.Element {
  const blocks = parseMarkdown(source);
  const offset = headingOffset(blocks);
  return <div class="markdown">{blocks.map((block, index) => renderBlock(block, index, offset, renderCitation))}</div>;
}
