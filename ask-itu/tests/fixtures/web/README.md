# Web app test fixtures

1. `tool_results.json`: 9 real Governance & Provenance Envelopes, recorded on 2026-12-29 from the MCP server over Streamable HTTP while capturing the scripted replays. Each entry holds the tool name, the arguments sent and the envelope returned. The fake MCP gateway of the tests answers from this file.
2. `chat_completion_tool_calls.json`: an OpenAI-compatible Chat Completions response in which the model requests two tool calls in one assistant message. Written by hand in the documented response format; no provider was called.
3. `chat_completion_answer.json`: an OpenAI-compatible response with a final text answer and a `usage` block. Written by hand in the same format.
4. `chat_error_401.json`: an error body of the kind providers send for a bad key. It echoes a key on purpose: the tests check that the adapter never forwards it.

To refresh item 1, run `uv run python -m web_app.capture_replays` against a live MCP server and rebuild the file from the `tool_start` and `tool_result` events of the transcripts in `src/web_app/replays/`.
