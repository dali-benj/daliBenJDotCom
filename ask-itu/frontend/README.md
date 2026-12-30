# One-ITU Intelligence Gateway: frontend

Single-page app (Vite, TypeScript strict, Preact). Unofficial independent proof of concept, not affiliated with the ITU.

The page has one column: a question box, example questions under it, and the answer with numbered sources. The switch "Show what happened under the hood" adds the technical view: the 3 steps of a turn, each MCP tool call with its full response, and the reference check (an outline of which standards cite a replaced edition).

1. Install: `npm ci` (Node 20 or newer).
2. Develop with the built-in mock API: `npm run dev`, then open `http://localhost:5173/portfolio/ask-itu/`.
3. Mock switches (environment variables): `MOCK_LLM=down` (every turn is a cached replay), `MOCK_FAIL=config` (retry screen), `MOCK_DELAY_SCALE=0.2` (faster stream). Prompts `mock:429`, `mock:error`, `mock:drop` and `mock:replay` trigger the matching failure or mode.
4. Develop against the real backend: `BACKEND_URL=http://127.0.0.1:8000 npm run dev` forwards `api/`, `health` and `mcp` under the base path, paths unchanged, and turns the mock off.
5. Build: `npm run build` writes `dist/`. The base path defaults to `/portfolio/ask-itu/`; override it with `VITE_BASE_PATH=/other/path/ npm run build`.
6. Check the build: `npm run check:dist` (no reference outside the base path, no third-party host, no inline script, JS and CSS under 250 KB gzipped).
7. Test and type-check: `npm test` (Vitest) and `npm run typecheck` (`tsc --noEmit`).
8. Contrast table for the design tokens (WCAG 2.1 AA): `npm run check:contrast`.
9. Preview the build: `npm run preview` serves `dist/` on port 4173 with the production Content-Security-Policy header and the mock API.
10. The mock data in `mock/` is illustrative. It is not part of the build and it is not ITU text.
11. `mock/recorded/` holds responses recorded from the real web backend and MCP server (API JSON and SSE turns). `src/api/recorded.test.tsx` runs the reducer and the views on them. The two `turn-live-*` files were recorded with a local stand-in for the LLM provider: tool calls and envelopes are real, the model text is not.
