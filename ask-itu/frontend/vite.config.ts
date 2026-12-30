/// <reference types="vitest/config" />
import { defineConfig } from "vite";

import { mockApiPlugin } from "./mock/plugin.ts";

const DEFAULT_BASE_PATH = "/portfolio/ask-itu/";

/** Vite requires the base to start and end with a slash (REQ-CM-001). */
function normaliseBasePath(raw: string | undefined): string {
  const trimmed = (raw ?? "").trim().replace(/^\/+|\/+$/g, "");
  return trimmed === "" ? (raw === undefined ? DEFAULT_BASE_PATH : "/") : `/${trimmed}/`;
}

const base = normaliseBasePath(process.env.VITE_BASE_PATH);

/**
 * Development only. With BACKEND_URL set (for example http://127.0.0.1:8000) the dev and preview servers
 * forward api/, health and mcp to that backend, paths unchanged. Without it they answer from the mock.
 */
const backend = (process.env.BACKEND_URL ?? "").trim();
const proxy = Object.fromEntries(
  ["api", "health", "mcp"].map((route) => [`${base}${route}`, { target: backend, changeOrigin: true }]),
);
const forward = backend === "" ? {} : { proxy };

export default defineConfig({
  base,
  plugins: backend === "" ? [mockApiPlugin(base)] : [],
  oxc: { jsx: { runtime: "automatic", importSource: "preact" } },
  build: {
    outDir: "dist",
    target: "es2022",
    sourcemap: false,
    assetsInlineLimit: 0,
  },
  server: { port: 5173, strictPort: false, ...forward },
  preview: { port: 4173, strictPort: false, ...forward },
  test: {
    environment: "node",
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
