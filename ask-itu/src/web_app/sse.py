"""Server-Sent Events response for the chat stream (REQ-FN-402, REQ-PF-004, REQ-CM-003).

A pure ASGI response, written here instead of using a streaming helper, for three properties:

* the first event is written as soon as the turn produces it (stream start well under 500 ms);
* a comment line (`: ping`) is written when nothing was sent for `ping_interval_s`, so proxies and
  browsers keep the connection during a slow model call;
* when the client disconnects, the turn is cancelled at once, which stops model and tool calls and
  frees the turn's concurrency slot.

Headers tell every hop not to buffer: `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import anyio
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

from .events import SSE_PING, EventSink, encode_sse

TurnProducer = Callable[[EventSink], Awaitable[None]]

PING_INTERVAL_S = 15.0


class SseResponse(Response):
    media_type = "text/event-stream"

    def __init__(
        self,
        producer: TurnProducer,
        *,
        ping_interval_s: float = PING_INTERVAL_S,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._producer = producer
        self._ping_interval_s = ping_interval_s
        self._on_close = on_close  # called exactly once when the stream ends, however it ends
        self.status_code = 200
        self.background = None
        self.init_headers({"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self._stream(receive, send)
        finally:
            on_close, self._on_close = self._on_close, None
            if on_close is not None:
                on_close()

    async def _stream(self, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
        outbox, inbox = anyio.create_memory_object_stream[bytes](max_buffer_size=64)
        last_write = [anyio.current_time()]

        async def sink(event_type: str, data: dict[str, Any]) -> None:
            await outbox.send(encode_sse(event_type, data))

        async def produce() -> None:
            try:
                await self._producer(sink)
            finally:
                outbox.close()

        async def keep_alive() -> None:
            # Pings go through the same queue as events, so only one task ever writes to the socket.
            try:
                while True:
                    await anyio.sleep(max(0.05, last_write[0] + self._ping_interval_s - anyio.current_time()))
                    if anyio.current_time() - last_write[0] >= self._ping_interval_s:
                        last_write[0] = anyio.current_time()
                        await outbox.send(SSE_PING)
            except (anyio.ClosedResourceError, anyio.BrokenResourceError):
                return

        async with anyio.create_task_group() as group:

            async def watch_disconnect() -> None:
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        group.cancel_scope.cancel()
                        return

            group.start_soon(produce)
            group.start_soon(keep_alive)
            group.start_soon(watch_disconnect)
            try:
                async with inbox:
                    async for chunk in inbox:
                        await send({"type": "http.response.body", "body": chunk, "more_body": True})
                        last_write[0] = anyio.current_time()
            except OSError:  # the server reports a client that went away as an OSError on send
                pass
            group.cancel_scope.cancel()

        try:
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        except OSError:
            pass
