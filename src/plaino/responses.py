"""One explicit Responses API request at a time, without retries or tool execution."""

import http.client
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from urllib.parse import quote, urlsplit

from .cancellation import CancellationToken


MAX_DIRECT_BODY_BYTES = 8 * 1024 * 1024
"""Maximum successful direct response body size, in bytes before UTF-8 decoding."""

MAX_TRAILER_BYTES = 64 * 1024
"""Maximum consumed trailer-section bytes, including all CRLFs and its blank line."""

MAX_TRAILER_FIELDS = 100
"""Maximum nonempty lines in a consumed HTTP trailer section."""


class ResponsesError(Exception):
    """Base class for client failures; messages omit request and provider contents."""


class ResponsesTransportError(ResponsesError):
    """The connection failed; the remote turn's outcome may be unknown."""


class ResponsesProtocolError(ResponsesError):
    """The provider returned an invalid or unfinished response."""


class ResponsesHTTPError(ResponsesError):
    """A non-success HTTP status, with up to 64 KiB of original body evidence."""

    def __init__(self, status_code: int, body: bytes):
        self.status_code = status_code
        self.body = body
        super().__init__(f"Responses endpoint returned HTTP {status_code}")


class ResponsesProviderError(ResponsesError):
    """A provider-declared failure, retaining its response or stream event."""

    def __init__(self, *, response=None, event=None):
        self.response = response
        self.event = event
        super().__init__("Responses provider reported a failed or cancelled turn")


class _ResponsesHTTPResponse(http.client.HTTPResponse):
    """Validate encountered transfer-chunk boundaries before reading more data."""

    def _get_chunk_left(self):
        if self.chunk_left == 0:
            # The stdlib discards these bytes without validating them. Consume
            # only this exhausted chunk's separator, then delegate size/trailer
            # parsing as usual. _safe_read preserves truncation as a transport
            # failure, and read1 can still deliver data before this boundary.
            if self._safe_read(2) != b"\r\n":
                raise ResponsesProtocolError("Invalid HTTP chunk-data separator")
            self.chunk_left = None
        return super()._get_chunk_left()

    def _read_next_chunk_size(self):
        # Retain the stdlib acquisition bound, but validate the spelling before
        # int(..., 16) can accept signs, whitespace, underscores or a 0x prefix.
        line = self.fp.readline(http.client._MAXLINE + 1)
        if len(line) > http.client._MAXLINE:
            raise http.client.LineTooLong("chunk size")
        if not line.endswith(b"\n"):
            raise http.client.IncompleteRead(b"")
        if not line.endswith(b"\r\n"):
            raise ResponsesProtocolError("Invalid HTTP chunk-size line ending")
        token = line[:-2].split(b";", 1)[0]
        digits = token.removeprefix(b"-")
        if not digits or any(byte not in b"0123456789abcdefABCDEF" for byte in digits):
            raise ResponsesProtocolError("Invalid HTTP chunk size token")
        # Preserve the established diagnostic for negative-size fixtures.
        if token.startswith(b"-"):
            raise ResponsesProtocolError("Invalid negative HTTP chunk size")
        return int(token, 16)

    def _read_and_discard_trailer(self):
        # A zero chunk completes the body only after a CRLF-terminated trailer
        # section. Validate each encountered line before accepting its terminator.
        total_bytes = 0
        fields = 0
        while True:
            line = self.fp.readline(http.client._MAXLINE + 1)
            if len(line) > http.client._MAXLINE:
                raise http.client.LineTooLong("trailer line")
            if not line.endswith(b"\n"):
                raise http.client.IncompleteRead(b"")
            if not line.endswith(b"\r\n"):
                raise ResponsesProtocolError("Invalid HTTP trailer line ending")
            total_bytes += len(line)
            if total_bytes > MAX_TRAILER_BYTES:
                raise ResponsesProtocolError("HTTP trailer section exceeds byte limit")
            if line == b"\r\n":
                return
            fields += 1
            if fields > MAX_TRAILER_FIELDS:
                raise ResponsesProtocolError("HTTP trailer section exceeds field limit")


def _invalid_constant(value):
    raise ValueError("Non-finite JSON number")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _unique_members(pairs):
    value = {}
    for name, member in pairs:
        if name in value:
            raise ValueError("Duplicate JSON member")
        value[name] = member
    return value


def _validate_direct_strings(value):
    """Check decoded scalar strings with a depth-sized stack over bounded JSON."""
    pending = [iter((value,))]
    while pending:
        try:
            member = next(pending[-1])
        except StopIteration:
            pending.pop()
            continue
        if isinstance(member, str):
            member.encode("utf-8")
        elif isinstance(member, dict):
            for key in member:
                key.encode("utf-8")
            pending.append(iter(member.values()))
        elif isinstance(member, list):
            pending.append(iter(member))


def _validate_object_keys(value, ancestors):
    """Reject lossy JSON key coercion without changing accepted containers."""
    if not isinstance(value, (dict, list, tuple)):
        return
    identity = id(value)
    if identity in ancestors:
        raise ValueError("Circular JSON container")
    ancestors.add(identity)
    try:
        if isinstance(value, dict):
            for key, member in value.items():
                if not isinstance(key, str):
                    raise ValueError("JSON object keys must be strings")
                _validate_object_keys(member, ancestors)
        else:
            for member in value:
                _validate_object_keys(member, ancestors)
    finally:
        ancestors.remove(identity)


def _response(value, *, inspection=False, include_failed_response=False):
    if not isinstance(value, dict):
        raise ResponsesProtocolError("Expected a JSON response object")
    status = value.get("status")
    error = value.get("error")
    if inspection and include_failed_response and status == "failed":
        if not isinstance(error, dict) or not all(
            isinstance(error.get(field), str) and error[field].strip() for field in ("code", "message")
        ):
            raise ResponsesProtocolError("Failed response requires a nonblank error code and message")
    elif error is not None:
        raise ResponsesProviderError(response=value)
    if not isinstance(value.get("id"), str) or not value["id"]:
        raise ResponsesProtocolError("Response is missing its id")
    if status in ("failed", "cancelled") and not inspection:
        raise ResponsesProviderError(response=value)
    if status not in ("completed", "incomplete", "queued", "in_progress", "failed", "cancelled"):
        raise ResponsesProtocolError("Response has an unsupported status")
    if not isinstance(value.get("output"), list):
        raise ResponsesProtocolError("Response output must be an array")
    return value


class ResponsesClient:
    """Synchronous standard-library HTTP client for a configured API base URL."""

    def __init__(self, base_url, api_key=None, timeout=60, *,
                 max_stream_bytes: int | None = None,
                 stream_cancellation: CancellationToken | None = None):
        if not isinstance(base_url, str) or any(
            ord(c) <= 32 or ord(c) == 127 or 0xD800 <= ord(c) <= 0xDFFF
            for c in base_url
        ):
            raise ValueError("base_url must be an absolute HTTP(S) URL") from None
        try:
            url = urlsplit(base_url)
            port = url.port
            host = url.hostname
        except ValueError:
            raise ValueError("base_url must be an absolute HTTP(S) URL") from None
        if (url.scheme not in ("http", "https") or not host
                or url.username is not None or url.password is not None
                or url.query or url.fragment):
            raise ValueError("base_url must be HTTP(S), without credentials, query or fragment") from None
        path = url.path.rstrip("/")
        path = path if path.endswith("/responses") else path + "/responses"
        try:
            # Match http.client's Host encoding without changing the configured
            # hostname or constructing a connection. ASCII hosts bypass IDNA.
            try:
                host.encode("ascii")
            except UnicodeEncodeError:
                host.encode("idna")
            path.encode("ascii")
        except UnicodeError:
            raise ValueError("base_url must be an absolute HTTP(S) URL") from None
        if api_key is not None and (
            not isinstance(api_key, str) or not api_key
            or any(ord(c) < 33 or ord(c) > 126 for c in api_key)
        ):
            raise ValueError("api_key must be a nonempty printable ASCII token")
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be a finite positive number of seconds")
        if max_stream_bytes is not None:
            if type(max_stream_bytes) is not int:
                raise TypeError("max_stream_bytes must be an integer or None")
            if max_stream_bytes < 1:
                raise ValueError("max_stream_bytes must be positive")
        if stream_cancellation is not None and not isinstance(stream_cancellation, CancellationToken):
            raise TypeError("stream_cancellation must be a CancellationToken or None")
        self._max_stream_bytes = max_stream_bytes
        self._stream_cancellation = stream_cancellation
        self._scheme = url.scheme
        self._host = host
        self._port = port
        self._path = path
        self._api_key = api_key
        self._timeout = timeout

    @staticmethod
    def _body(payload, stream):
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        if not isinstance(payload.get("model"), str) or not payload["model"].strip():
            raise ValueError("payload requires an explicit nonempty model")
        if not isinstance(payload.get("input"), (str, list)):
            raise ValueError("payload requires explicit string or array input")
        if "instructions" in payload and payload["instructions"] is not None and not isinstance(payload["instructions"], str):
            raise ValueError("instructions must be a string or null")
        if "tools" in payload and (
            not isinstance(payload["tools"], list)
            or any(not isinstance(tool, dict) for tool in payload["tools"])
        ):
            raise ValueError("tools must be an array of objects")
        try:
            _validate_object_keys(payload, set())
            return json.dumps({**payload, "stream": stream}, ensure_ascii=False,
                              allow_nan=False).encode("utf-8")
        except (TypeError, ValueError, UnicodeError, RecursionError):
            raise ValueError("payload must contain finite, UTF-8 JSON values with string object keys") from None

    @contextmanager
    def _post(self, body, stream):
        # Preserve the existing submission boundary for injected transports.
        with self._request("POST", self._path, body=body, stream=stream) as response:
            yield response

    @contextmanager
    def _request(self, method, path, *, body=None, stream=False):
        connection_type = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        connection = connection_type(self._host, self._port, timeout=self._timeout)
        connection.response_class = _ResponsesHTTPResponse
        response = None
        headers = {
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self._api_key is not None:
            headers["Authorization"] = "Bearer " + self._api_key
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            if not 200 <= response.status < 300:
                raise ResponsesHTTPError(response.status, response.read(65536))
            media_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
            if stream:
                valid_type = media_type == "text/event-stream"
            else:
                valid_type = media_type == "application/json" or (
                    media_type.startswith("application/") and media_type.endswith("+json")
                )
            if not valid_type:
                raise ResponsesProtocolError("Unexpected response Content-Type")
            yield response
        except (OSError, http.client.HTTPException):
            raise ResponsesTransportError("Responses connection interrupted; remote outcome may be unknown") from None
        finally:
            try:
                connection.close()
            finally:
                if response is not None and not response.closed:
                    response.close()

    @staticmethod
    def _direct_response(response):
        # One extra byte detects overflow without waiting for the whole body.
        raw = response.read(MAX_DIRECT_BODY_BYTES + 1)
        if len(raw) > MAX_DIRECT_BODY_BYTES:
            raise ResponsesProtocolError(f"Responses body exceeds the {MAX_DIRECT_BODY_BYTES}-byte limit")
        # Unlike read(), read(n) does not raise on a short Content-Length body.
        if response.length not in (None, 0):
            raise http.client.IncompleteRead(raw)
        try:
            value = json.loads(raw.decode("utf-8"), parse_constant=_invalid_constant,
                               parse_float=_finite_float, object_pairs_hook=_unique_members)
            _validate_direct_strings(value)
        except (ValueError, UnicodeError, RecursionError):
            raise ResponsesProtocolError("Expected a UTF-8 JSON response") from None
        return value

    def create(self, payload: dict) -> dict:
        """POST once with stream=false and return the validated provider object."""
        body = self._body(payload, False)
        with self._post(body, False) as response:
            return _response(self._direct_response(response))

    def retrieve(self, response_id: str, *, include_failed_response: bool = False) -> dict:
        """GET one known outcome, optionally retaining a failed response with structured error details."""
        if type(include_failed_response) is not bool:
            raise TypeError("include_failed_response must be a bool")
        if not isinstance(response_id, str) or not response_id.strip():
            raise ValueError("response_id must be a nonblank Unicode scalar string") from None
        try:
            segment = quote(response_id, safe="", encoding="utf-8", errors="strict")
        except UnicodeError:
            raise ValueError("response_id must be a nonblank Unicode scalar string") from None
        # Even identities consisting solely of dots remain one literal segment.
        if segment in (".", ".."):
            segment = segment.replace(".", "%2E")
        with self._request("GET", self._path + "/" + segment) as response:
            value = _response(self._direct_response(response), inspection=True,
                              include_failed_response=include_failed_response)
        if value["id"] != response_id:
            raise ResponsesProtocolError("Inspection response identity mismatch")
        return value

    def stream(self, payload: dict) -> Iterator[dict]:
        """Lazily POST once; close this iterator to release a suspended stream."""
        body = self._body(payload, True)
        from .streaming import iter_sse

        options = {}
        if self._max_stream_bytes is not None:
            options["max_stream_bytes"] = self._max_stream_bytes
        if self._stream_cancellation is not None:
            self._stream_cancellation.checkpoint()
            options["cancellation"] = self._stream_cancellation

        with self._post(body, True) as response:
            def chunks():
                while chunk := response.read1(65536):
                    yield chunk

            for event in iter_sse(chunks(), **options):
                if not isinstance(event, dict) or not isinstance(event.get("type"), str) or not event["type"]:
                    raise ResponsesProtocolError("Expected a typed Responses stream event")
                kind = event["type"]
                if kind in ("error", "response.failed", "response.cancelled"):
                    raise ResponsesProviderError(response=event.get("response"), event=event)
                terminal = kind in ("response.completed", "response.incomplete")
                if terminal:
                    value = _response(event.get("response"))
                    if value["status"] != kind.removeprefix("response."):
                        raise ResponsesProtocolError("Terminal event and response status disagree")
                yield event
                if terminal:
                    return
            raise ResponsesProtocolError("Stream ended before a terminal response event")
