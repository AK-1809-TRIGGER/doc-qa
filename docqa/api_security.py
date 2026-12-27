"""Small ASGI guard for a bounded, private, CPU-only retrieval endpoint."""

from dataclasses import dataclass, field
import asyncio
import hmac
import ipaddress
import os
from threading import BoundedSemaphore

from starlette.responses import JSONResponse

MAX_BODY_BYTES = 256 * 1024
MAX_DOCUMENT_CHARS = 60_000
MAX_INDEX_CHUNKS = 128


@dataclass(frozen=True)
class APISettings:
    mode: str = "loopback"
    token: bytes = field(default=b"", repr=False)

    def __post_init__(self):
        if self.mode not in {"loopback", "protected"}:
            raise ValueError("DOCQA_API_MODE must be loopback or protected.")
        if self.mode == "protected" and not 32 <= len(self.token) <= 512:
            raise ValueError("Protected mode requires a DOCQA_API_TOKEN of 32–512 bytes.")

    @classmethod
    def from_environment(cls):
        return cls(
            mode=os.environ.get("DOCQA_API_MODE", "loopback"),
            token=os.environ.get("DOCQA_API_TOKEN", "").encode("utf-8"),
        )


class QueryGuard:
    """Reject unauthorized or oversized bodies before parsing/model work."""

    def __init__(self, app, settings: APISettings):
        self.app = app
        self.settings = settings
        self._slot = BoundedSemaphore(1)

    def _authorized(self, scope, headers):
        if self.settings.mode == "protected":
            supplied = headers.get(b"x-docqa-token", b"")
            return len(supplied) <= 512 and hmac.compare_digest(supplied, self.settings.token)
        # Never trust X-Forwarded-For here. Run the app with proxy headers off.
        try:
            return ipaddress.ip_address(scope.get("client", ("", 0))[0]).is_loopback
        except (TypeError, ValueError, IndexError):
            return False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def safe_send(message):
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() not in
                           {b"cache-control", b"x-content-type-options"}]
                headers.extend([(b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff")])
                message = {**message, "headers": headers}
            await send(message)

        async def reject(status, detail, headers=None):
            return await JSONResponse({"detail": detail}, status_code=status, headers=headers)(
                scope, receive, safe_send
            )

        # Probe endpoint carries no data; all other routes, including docs, are protected.
        headers = dict(scope.get("headers", []))
        if scope.get("path") == "/health" and scope.get("method") == "GET":
            return await self.app(scope, receive, safe_send)
        if not self._authorized(scope, headers):
            return await reject(401, "Authentication required.")

        if scope.get("path") != "/query" or scope.get("method") != "POST":
            return await self.app(scope, receive, safe_send)

        if headers.get(b"content-type", b"").split(b";", 1)[0].lower().strip() != b"application/json":
            return await reject(415, "Use application/json.")
        if headers.get(b"content-encoding", b"identity").lower() != b"identity":
            return await reject(415, "Compressed request bodies are not supported.")
        length = headers.get(b"content-length")
        if length is not None:
            try:
                announced = int(length)
            except ValueError:
                return await reject(400, "Invalid Content-Length.")
            if announced < 0:
                return await reject(400, "Invalid Content-Length.")
            if announced > MAX_BODY_BYTES:
                return await reject(413, "Request body exceeds 256 KiB.")

        # Fail fast instead of queueing arbitrary CPU or request-body work.
        if not self._slot.acquire(blocking=False):
            return await reject(429, "Retrieval is busy; retry shortly.", {"Retry-After": "1"})
        try:
            body = bytearray()
            try:
                async with asyncio.timeout(10):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > MAX_BODY_BYTES:
                            return await reject(413, "Request body exceeds 256 KiB.")
                        body.extend(chunk)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                return await reject(408, "Request body read timed out.")

            replayed = False

            async def replay():
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await self.app(scope, replay, safe_send)
        finally:
            self._slot.release()
