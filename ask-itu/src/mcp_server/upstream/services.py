"""Builds Suite A's upstream clients once per process, on first use (REQ-QA-001, REQ-QA-006).

Nothing here runs at import time: the MCP server starts, and Suites B and C work, with no network
and with an invalid `ONE_ITU_ICT_SOURCE`.

`ONE_ITU_ICT_SOURCE` selects the ICT indicator source: `auto` (default), `datahub` or `data360`.
It also decides the outbound allowlist: the World Bank host is reachable only in `auto` and
`data360` mode. An invalid value fails the four ICT tools with CONFIGURATION_ERROR; the liaison
tool does not depend on it and keeps working.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import cast

from ..governance import GatewayError
from ..runtime import get_runtime
from .cache import ApiCache
from .data360 import Data360Provider
from .datahub import DataHubV2Provider
from .datatracker import DatatrackerClient
from .http import UpstreamClient, allowed_hosts
from .ict import ICT_MODES, IctMode, IctSource

ICT_SOURCE_ENV = "ONE_ITU_ICT_SOURCE"
HTTP_CLIENT_KEY = "live_data.http_client"   # tests place an UpstreamClient with a mock transport here
_SERVICES_KEY = "live_data.services"


@dataclass(frozen=True)
class LiveDataServices:
    liaisons: DatatrackerClient
    ict_source: IctSource | None  # None: ONE_ITU_ICT_SOURCE holds an unknown value

    @property
    def ict(self) -> IctSource:
        if self.ict_source is None:
            raise GatewayError(
                "CONFIGURATION_ERROR",
                "The ICT data source of this gateway is not configured correctly.",
                hint=f"The operator must set {ICT_SOURCE_ENV} to one of: {', '.join(ICT_MODES)}.",
                status_code=500,
            )
        return self.ict_source


def ict_mode() -> IctMode | None:
    """The configured ICT source, or None for an unknown value. An unknown value is never read as `auto`."""
    raw = os.environ.get(ICT_SOURCE_ENV, "").strip().lower() or "auto"
    return cast(IctMode, raw) if raw in ICT_MODES else None


def get_services() -> LiveDataServices:
    rt = get_runtime()
    services = rt.cache.get(_SERVICES_KEY)
    if services is None:
        mode = ict_mode()
        http = rt.cache.get(HTTP_CLIENT_KEY)
        if http is None:
            http = UpstreamClient(rt.settings, allowed_hosts(mode or "datahub"))
            rt.cache[HTTP_CLIENT_KEY] = http
            rt.on_close(http.aclose)
        cache = ApiCache(rt.runtime_db, stale_retention_days=rt.settings.stale_retention_days)
        services = LiveDataServices(
            liaisons=DatatrackerClient(http, cache, rt.settings),
            ict_source=mode and IctSource(
                mode,
                datahub=DataHubV2Provider(http, cache, rt.settings) if mode != "data360" else None,
                data360=Data360Provider(http, cache, rt.settings) if mode != "datahub" else None,
            ),
        )
        rt.cache[_SERVICES_KEY] = services
    return services
