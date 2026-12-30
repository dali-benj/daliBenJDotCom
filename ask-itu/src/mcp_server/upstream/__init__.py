"""Upstream access for Suite A: HTTP client, runtime.db cache and the provider clients (SAD VC-01.2).

Only `mcp_server.suites.live_data` imports this package. Suites B and C read the local corpus and
never touch it, so an upstream outage cannot reach them (REQ-QA-001).
"""
