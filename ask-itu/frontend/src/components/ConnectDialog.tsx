/**
 * "Connect MCP client" dialog (REQ-UI-005, REQ-US-003): the Streamable HTTP endpoint, copy-ready
 * client configuration snippets and the live tool catalog read from the MCP server.
 */

import type { JSX } from "preact";

import type { AppConfig, Suite, ToolCatalog, ToolInfo } from "../api/types";
import { SUITE_NAMES } from "../state/labels";
import { CopyButton } from "./CopyButton";
import { Dialog } from "./Dialog";
import { CheckIcon } from "./icons";
import { JsonView, prettyJson } from "./JsonView";
import { Pill, SuiteChip } from "./Pills";

export interface Snippet {
  id: string;
  title: string;
  where: string;
  code: string;
}

const SERVER_KEY = "one-itu";

/** Configuration snippets for common MCP clients. The URL always comes from api/config. */
export function clientSnippets(mcpUrl: string): Snippet[] {
  return [
    {
      id: "claude-code",
      title: "Claude Code",
      where: "Run in a terminal",
      code: `claude mcp add --transport http ${SERVER_KEY} ${mcpUrl}`,
    },
    {
      id: "generic-json",
      title: "Generic JSON (mcpServers)",
      where: "Clients that read an mcpServers block, for example .mcp.json",
      code: prettyJson({ mcpServers: { [SERVER_KEY]: { type: "http", url: mcpUrl } } }),
    },
    {
      id: "vscode",
      title: "VS Code",
      where: "Save as .vscode/mcp.json in a workspace",
      code: prettyJson({ servers: { [SERVER_KEY]: { type: "http", url: mcpUrl } } }),
    },
    {
      id: "stdio",
      title: "Local stdio",
      where: "From a checkout of the repository, no network endpoint needed",
      code: "uv run python -m mcp_server",
    },
  ];
}

function ToolEntry({ tool }: { tool: ToolInfo }): JSX.Element {
  const readOnly = tool.annotations.readOnlyHint && !tool.annotations.destructiveHint;
  return (
    <li class="catalog__tool">
      <details>
        <summary>
          <span class="mono catalog__name">{tool.name}</span>
          {tool.title ? <span class="catalog__title">{tool.title}</span> : null}
          {readOnly ? <Pill tone="good" icon={<CheckIcon size={13} />} label="READ-ONLY" /> : null}
        </summary>
        <p class="catalog__description">{tool.description}</p>
        <dl class="prov">
          <dt>Annotations</dt>
          <dd class="mono">
            readOnlyHint: {String(tool.annotations.readOnlyHint)}, destructiveHint: {String(tool.annotations.destructiveHint)},
            idempotentHint: {String(tool.annotations.idempotentHint)}
          </dd>
        </dl>
        <div class="snippet__head">
          <h5>Input schema</h5>
          <CopyButton text={() => prettyJson(tool.input_schema)} what={`input schema of ${tool.name}`} compact />
        </div>
        <JsonView value={tool.input_schema} label={`Input schema of ${tool.name}`} maxHeight={280} />
      </details>
    </li>
  );
}

interface ConnectDialogProps {
  open: boolean;
  config: AppConfig;
  catalog: ToolCatalog | null;
  catalogError: string | null;
  onRetryCatalog: () => void;
  onClose: () => void;
}

const SUITES: readonly Suite[] = ["A", "B", "C"];

export function ConnectDialog({ open, config, catalog, catalogError, onRetryCatalog, onClose }: ConnectDialogProps): JSX.Element {
  const mcpUrl = config.app.public_mcp_url;
  return (
    <Dialog id="connect-dialog" title="Connect your MCP client" open={open} onClose={onClose} wide>
      <section aria-labelledby="connect-endpoint">
        <h3 id="connect-endpoint">Endpoint</h3>
        <p>
          The same MCP server that powers this page is public. Transport: Streamable HTTP. Every tool is read-only,
          no authentication, {config.limits.mcp_requests_per_minute} requests per minute per IP address, responses
          capped at {Math.round(config.limits.max_payload_bytes / 1024)} KB.
        </p>
        <div class="endpoint">
          <code class="endpoint__url">{mcpUrl}</code>
          <CopyButton text={mcpUrl} what="MCP endpoint URL" />
        </div>
      </section>

      <section aria-labelledby="connect-snippets">
        <h3 id="connect-snippets">Client configuration</h3>
        <ul class="snippets">
          {clientSnippets(mcpUrl).map((snippet) => (
            <li key={snippet.id} class="snippet">
              <div class="snippet__head">
                <div>
                  <h4>{snippet.title}</h4>
                  <p class="muted">{snippet.where}</p>
                </div>
                <CopyButton text={snippet.code} what={`${snippet.title} configuration`} compact />
              </div>
              <pre class="json" tabIndex={0} role="group" aria-label={`${snippet.title} configuration`}>
                <code>{snippet.code}</code>
              </pre>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="connect-catalog">
        <h3 id="connect-catalog">Tool catalog</h3>
        {catalog ? (
          <>
            <p class="muted">
              Listed live from the server: <span class="mono">{catalog.server.name}</span> version{" "}
              <span class="mono">{catalog.server.version}</span>, MCP protocol{" "}
              <span class="mono">{catalog.protocol_version}</span>, {catalog.tools.length} tools.
            </p>
            {SUITES.map((suite) => {
              const tools = catalog.tools.filter((tool) => tool.suite === suite);
              return tools.length === 0 ? null : (
                <div key={suite} class="catalog__suite">
                  <h4>
                    <SuiteChip suite={suite} /> {SUITE_NAMES[suite]} <span class="muted">({tools.length})</span>
                  </h4>
                  <ul class="catalog__list">
                    {tools.map((tool) => (
                      <ToolEntry key={tool.name} tool={tool} />
                    ))}
                  </ul>
                </div>
              );
            })}
          </>
        ) : catalogError ? (
          <div class="errorbox" role="alert">
            <div>
              <p>
                <strong>The tool catalog could not be loaded.</strong> {catalogError}
              </p>
              <button type="button" class="btn btn--secondary" onClick={onRetryCatalog}>
                Retry
              </button>
            </div>
          </div>
        ) : (
          <p class="muted" role="status">
            Loading the tool catalog from the MCP server.
          </p>
        )}
      </section>
    </Dialog>
  );
}
