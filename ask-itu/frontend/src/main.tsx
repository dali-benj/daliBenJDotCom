/**
 * Entry point. Fonts are bundled from npm packages and served from the app's own origin and base path:
 * the page makes no request to any third-party host (REQ-UI-001, REQ-CM-001).
 */

import "@fontsource-variable/inter/wght.css";
import "@fontsource-variable/inter/wght-italic.css";
import "@fontsource-variable/jetbrains-mono/wght.css";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/app.css";
import "./styles/dialogs.css";
import "./styles/hood.css";

import { render } from "preact";

import { App } from "./app";

const root = document.getElementById("app");
if (root) {
  render(<App />, root);
}
