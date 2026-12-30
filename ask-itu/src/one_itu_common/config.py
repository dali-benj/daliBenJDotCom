"""Environment-driven configuration shared by the MCP server, the web app and the ingestion CLI.

Every value has a default that works for a local checkout, so `python -m mcp_server`
runs with no `.env` file at all. Secrets (LLM_API_KEY, ONE_ITU_AUDIT_SALT) are read only
from the environment and never have a usable default (REQ-QA-005).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PUBLIC_BASE_PATH = "/portfolio/ask-itu"

# The only hosts the gateway may contact for data (REQ-QA-006, SAD CR-04).
ALLOWED_UPSTREAM_HOSTS: frozenset[str] = frozenset({"api.datahub.itu.int", "datatracker.ietf.org"})


def _project_root() -> Path:
    """Folder that holds `data/`. In the container this is /app; locally it is the `ask-itu` checkout."""
    override = os.environ.get("ONE_ITU_HOME")
    if override:
        return Path(override)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "data").is_dir():
            return parent
    return Path.cwd()


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- storage -----------------------------------------------------------------
    corpus_db: Path
    runtime_db: Path

    # --- governance (REQ-FN-003, REQ-FN-004) ---------------------------------------
    max_payload_bytes: int
    audit_salt: str
    audit_retention_days: int

    # --- upstream APIs (REQ-FN-106, REQ-PF-003) ------------------------------------
    http_timeout_s: float
    http_user_agent: str
    ttl_series_s: int
    ttl_catalog_s: int
    ttl_liaison_s: int
    stale_retention_days: int

    # --- MCP server ----------------------------------------------------------------
    mcp_host: str
    mcp_port: int
    mcp_allowed_hosts: tuple[str, ...]
    mcp_allowed_origins: tuple[str, ...]

    # --- web app -------------------------------------------------------------------
    root_path: str
    public_base_url: str
    mcp_url: str
    cors_allow_origin: str
    chat_turns_per_minute: int
    chat_turns_per_day: int  # per address, over the last 24 hours; 0 switches the limit off
    mcp_requests_per_minute: int

    # --- LLM provider (REQ-SW-004, REQ-QA-004) -------------------------------------
    llm_provider: str  # "anthropic" (Claude API, official SDK) or "openai" (any OpenAI-compatible endpoint)
    llm_effort: str
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_timeout_s: float
    llm_max_tool_rounds: int
    llm_max_output_tokens: int
    llm_daily_token_budget: int
    llm_daily_usd_cap: float
    llm_usd_per_mtok_input: float
    llm_usd_per_mtok_output: float

    @property
    def llm_configured(self) -> bool:
        if self.llm_provider == "anthropic":
            return bool(self.llm_api_key and self.llm_model)
        return bool(self.llm_api_key and self.llm_base_url and self.llm_model)

    @property
    def public_mcp_url(self) -> str:
        return f"{self.public_base_url.rstrip('/')}/mcp"


# Chosen on 2026-12-29 after a comparison on real questions (README, "LLM provider"): near-clean
# answers at half the price of claude-opus-5-6.
DEFAULT_CLAUDE_MODEL = "claude-sonnet-5-6"
# List prices in USD per million tokens (input, output), used for the daily USD cap when
# LLM_USD_PER_MTOK_INPUT / _OUTPUT are not set. Checked 2026-12; update when the price list changes.
CLAUDE_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


def load_settings() -> Settings:
    root = _project_root()
    data_dir = Path(_env_str("ONE_ITU_DATA_DIR", str(root / "data")))
    # LLM provider. LLM_PROVIDER=anthropic uses the Claude API through the official SDK; "openai" uses
    # any OpenAI-compatible endpoint (LLM_BASE_URL). Unset: Claude when a key exists and no base URL is set.
    llm_base_url = _env_str("LLM_BASE_URL", "").rstrip("/")
    llm_api_key = _env_str("LLM_API_KEY", "") or _env_str("CLAUDE_API_KEY", "")
    llm_provider = _env_str("LLM_PROVIDER", "").lower() or ("openai" if llm_base_url else "anthropic")
    llm_model = _env_str("LLM_MODEL", DEFAULT_CLAUDE_MODEL if llm_provider == "anthropic" else "")
    list_price = CLAUDE_USD_PER_MTOK.get(llm_model, (0.0, 0.0)) if llm_provider == "anthropic" else (0.0, 0.0)
    return Settings(
        corpus_db=Path(_env_str("ONE_ITU_CORPUS_DB", str(data_dir / "corpus.db"))),
        runtime_db=Path(_env_str("ONE_ITU_RUNTIME_DB", str(data_dir / "runtime" / "runtime.db"))),
        max_payload_bytes=_env_int("ONE_ITU_MAX_PAYLOAD_BYTES", 16 * 1024),
        audit_salt=_env_str("ONE_ITU_AUDIT_SALT", ""),
        audit_retention_days=_env_int("ONE_ITU_AUDIT_RETENTION_DAYS", 90),
        http_timeout_s=_env_float("ONE_ITU_HTTP_TIMEOUT_S", 10.0),
        http_user_agent=_env_str(
            "ONE_ITU_HTTP_USER_AGENT",
            "mcp-gateway/1.0 (read-only research client; python-httpx)",  # generic on purpose: set a contact URL in .env if wanted
        ),
        ttl_series_s=_env_int("ONE_ITU_TTL_SERIES_S", 6 * 3600),
        ttl_catalog_s=_env_int("ONE_ITU_TTL_CATALOG_S", 24 * 3600),
        ttl_liaison_s=_env_int("ONE_ITU_TTL_LIAISON_S", 3600),
        stale_retention_days=_env_int("ONE_ITU_STALE_RETENTION_DAYS", 7),
        mcp_host=_env_str("MCP_HOST", "127.0.0.1"),
        mcp_port=_env_int("MCP_PORT", 8001),
        mcp_allowed_hosts=tuple(
            h.strip()
            for h in _env_str(
                "MCP_ALLOWED_HOSTS",
                "dalibenj.com,www.dalibenj.com,mcp-server:8001,mcp-server,localhost:*,127.0.0.1:*",
            ).split(",")
            if h.strip()
        ),
        mcp_allowed_origins=tuple(
            o.strip()
            for o in _env_str(
                "MCP_ALLOWED_ORIGINS",
                "https://dalibenj.com,https://www.dalibenj.com,http://localhost:*,http://127.0.0.1:*",
            ).split(",")
            if o.strip()
        ),
        root_path=_env_str("ROOT_PATH", "").rstrip("/"),
        public_base_url=_env_str("PUBLIC_BASE_URL", f"https://dalibenj.com{PUBLIC_BASE_PATH}"),
        mcp_url=_env_str("MCP_URL", "http://127.0.0.1:8001/mcp"),
        cors_allow_origin=_env_str("CORS_ALLOW_ORIGIN", "https://dalibenj.com"),
        chat_turns_per_minute=_env_int("CHAT_TURNS_PER_MINUTE", 10),
        chat_turns_per_day=_env_int("CHAT_TURNS_PER_DAY", 10),
        mcp_requests_per_minute=_env_int("MCP_REQUESTS_PER_MINUTE", 30),
        llm_provider=llm_provider,
        llm_effort=_env_str("LLM_EFFORT", "medium"),
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_timeout_s=_env_float("LLM_TIMEOUT_S", 60.0),
        llm_max_tool_rounds=_env_int("LLM_MAX_TOOL_ROUNDS", 6),
        llm_max_output_tokens=_env_int("LLM_MAX_OUTPUT_TOKENS", 1500),
        llm_daily_token_budget=_env_int("LLM_DAILY_TOKEN_BUDGET", 2_000_000),
        llm_daily_usd_cap=_env_float("LLM_DAILY_USD_CAP", 5.0),
        llm_usd_per_mtok_input=_env_float("LLM_USD_PER_MTOK_INPUT", list_price[0]),
        llm_usd_per_mtok_output=_env_float("LLM_USD_PER_MTOK_OUTPUT", list_price[1]),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def reset_settings_cache() -> None:
    """Tests change environment variables and then call this."""
    get_settings.cache_clear()
