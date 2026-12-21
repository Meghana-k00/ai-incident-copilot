"""Bounded REST request body consumption."""

from starlette.responses import JSONResponse


MAX_REQUEST_BODY_BYTES = 256 * 1024


class RequestBodyLimitMiddleware:
    """Reject oversized HTTP request bodies before endpoint execution."""

    def __init__(
        self,
        app,
        max_bytes: int = MAX_REQUEST_BODY_BYTES,
    ):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError(
                "Request body limit must be a positive integer."
            )

        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def reject(status_code, detail):
            response = JSONResponse(
                status_code=status_code,
                content={"detail": detail},
            )
            await response(scope, receive, send)

        lengths = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"content-length"
        ]

        if lengths:
            if len(lengths) != 1:
                await reject(
                    400,
                    "Invalid Content-Length header.",
                )
                return

            raw_length = lengths[0]

            if not raw_length or not raw_length.isdigit():
                await reject(
                    400,
                    "Invalid Content-Length header.",
                )
                return

            normalized = raw_length.lstrip(b"0") or b"0"
            maximum = str(self.max_bytes).encode("ascii")

            if (
                len(normalized) > len(maximum)
                or (
                    len(normalized) == len(maximum)
                    and normalized > maximum
                )
            ):
                await reject(
                    413,
                    "Request body exceeds the permitted size.",
                )
                return

        body = bytearray()

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                return

            if message["type"] != "http.request":
                continue

            chunk = message.get("body", b"")

            if len(body) + len(chunk) > self.max_bytes:
                await reject(
                    413,
                    "Request body exceeds the permitted size.",
                )
                return

            body.extend(chunk)

            if not message.get("more_body", False):
                break

        buffered_body = bytes(body)
        del body

        delivered = False

        async def replay_receive():
            nonlocal delivered

            if not delivered:
                delivered = True

                return {
                    "type": "http.request",
                    "body": buffered_body,
                    "more_body": False,
                }

            return await receive()

        await self.app(
            scope,
            replay_receive,
            send,
        )
