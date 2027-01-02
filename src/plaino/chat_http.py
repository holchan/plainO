"""Single-attempt HTTP transport for native, non-streaming text chat."""

from contextlib import closing
import http.client
import json
import re
import ssl
from threading import TIMEOUT_MAX
from urllib.parse import urlsplit

from .chat_completions import _snapshot
from .providers import SnapshotLimits
from .responses import (
    MAX_TRAILER_BYTES, MAX_TRAILER_FIELDS, ResponsesClient, ResponsesProtocolError,
    ResponsesTransportError, _ResponsesHTTPResponse,
)


_TOKEN = rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
_QUOTED = rb'"(?:[\t !\x23-\x5b\x5d-\x7e\x80-\xff]|\\[\t -~\x80-\xff])*"'
_CHUNK_LINE = re.compile(
    rb"([0-9a-fA-F]+)(?:[ \t]*;[ \t]*" + _TOKEN
    + rb"(?:[ \t]*=[ \t]*(?:" + _TOKEN + rb"|" + _QUOTED + rb"))?)*\r\n"
)


class _ChatCompletionsHTTPResponse(_ResponsesHTTPResponse):
    """Read bounded HTTP/1.x heads before using the shared strict body reader."""

    def _read_head(self):
        budget = 64 * 1024
        line = self.fp.readline(budget + 1)
        status = re.fullmatch(rb"HTTP/1\.([01]) ([1-5][0-9]{2}) ([\t -~\x80-\xff]*)\r\n", line)
        if not status or len(line) > budget:
            raise ResponsesProtocolError("Invalid Chat Completions HTTP status line")
        self.version = 10 + int(status[1])
        self.code = self.status = int(status[2])
        self.reason = status[3].decode("latin-1")
        budget -= len(line)
        headers = http.client.HTTPMessage()
        while True:
            line = self.fp.readline(budget + 1)
            budget -= len(line)
            if budget < 0 or not line.endswith(b"\r\n"):
                raise ResponsesProtocolError("Invalid or oversized Chat Completions HTTP headers")
            if line == b"\r\n":
                return headers
            field = re.fullmatch(rb"([!#$%&'*+.^_`|~0-9A-Za-z-]+):([\t -~\x80-\xff]*)\r\n", line)
            if not field or len(headers) >= 100:
                raise ResponsesProtocolError("Invalid Chat Completions HTTP field section")
            headers[field[1].decode("ascii")] = field[2].strip(b" \t").decode("latin-1")

    def begin(self):
        if self.headers is not None:
            return
        for _ in range(9):
            headers = self._read_head()
            if self.status >= 200:
                break
            if self.status == 101 or "Transfer-Encoding" in headers or "Content-Length" in headers:
                raise ResponsesProtocolError("Unsupported informational HTTP reply")
        else:
            raise ResponsesProtocolError("Too many informational HTTP replies")
        self.headers = self.msg = headers
        self.will_close = True
        lengths = headers.get_all("Content-Length", [])
        transfers = headers.get_all("Transfer-Encoding", [])
        if (len(lengths) + len(transfers) > 1
                or lengths and not re.fullmatch(r"[0-9]+", lengths[0])
                or transfers and (self.version < 11 or (transfers[0].strip(" \t").lower() != "chunked"))):
            raise ResponsesProtocolError("Invalid Chat Completions HTTP framing")
        self.length = int(lengths[0]) if lengths else None
        self.chunked = bool(transfers)
        self.chunk_left = None

    def _read_next_chunk_size(self):
        line = self.fp.readline(http.client._MAXLINE + 1)
        if len(line) > http.client._MAXLINE:
            raise http.client.LineTooLong("chunk size")
        if not line.endswith(b"\n"):
            raise http.client.IncompleteRead(b"")
        match = _CHUNK_LINE.fullmatch(line)
        if not match:
            raise ResponsesProtocolError("Invalid Chat Completions chunk-size line or extension")
        return int(match[1], 16)

    def _read_and_discard_trailer(self):
        total_bytes = 0
        fields = 0
        while True:
            line = self.fp.readline(http.client._MAXLINE + 1)
            if len(line) > http.client._MAXLINE:
                raise http.client.LineTooLong("trailer line")
            if not line.endswith(b"\n"):
                raise http.client.IncompleteRead(b"")
            if not line.endswith(b"\r\n"):
                raise ResponsesProtocolError("Invalid Chat Completions trailer line ending")
            total_bytes += len(line)
            if total_bytes > MAX_TRAILER_BYTES:
                raise ResponsesProtocolError("Chat Completions trailer section exceeds byte limit")
            if line == b"\r\n":
                return
            fields += 1
            if fields > MAX_TRAILER_FIELDS or not re.fullmatch(
                    rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+:[\t -~\x80-\xff]*\r\n", line):
                raise ResponsesProtocolError("Invalid Chat Completions trailer field")


def _endpoint(base_url):
    try:
        if (type(base_url) is not str or not base_url.isprintable()
                or any(char.isspace() or char in "?#\\" for char in base_url)):
            raise ValueError
        url = urlsplit(base_url)
        host, port = url.hostname, url.port
        if (url.scheme not in ("http", "https") or not host or url.username is not None
                or port == 0 or url.netloc.endswith(":")
                or not re.fullmatch(r"[a-zA-Z0-9/._~!$&'()*+,;=:@%-]*", url.path)
                or re.search(r"%(?![a-fA-F0-9]{2})", url.path)):
            raise ValueError
        if ":" in host:
            if not re.fullmatch(r"\[[0-9a-fA-F:.]+\](?::[0-9]+)?", url.netloc):
                raise ValueError
        else:
            host = host.encode("idna").decode("ascii")
            if not re.fullmatch(r"[a-zA-Z0-9._-]+", host) or "[" in url.netloc:
                raise ValueError
    except ValueError:
        raise ValueError("base_url must be an HTTP(S) API prefix without credentials, query or fragment") from None
    connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    return connection, host, port or connection.default_port, url.path.rstrip("/") + "/chat/completions"


def _text_message(message):
    if (type(message) is not dict or message.keys() != {"role", "content"}
            or message["role"] not in ("system", "developer", "user", "assistant")):
        return False
    content = message["content"]
    return type(content) is str or (type(content) is list and all(
        type(part) is dict and part.keys() == {"type", "text"}
        and part["type"] == "text" and type(part["text"]) is str
        for part in content
    ))


def _body(native_request):
    try:
        request = _snapshot(native_request, SnapshotLimits())
        if (type(request) is not dict or request.keys() != {"model", "messages", "stream"}
                or type(request["model"]) is not str or not request["model"].strip()
                or request["stream"] is not False or type(request["messages"]) is not list
                or not all(map(_text_message, request["messages"]))):
            raise ValueError
        return json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Expected a bounded native Chat Completions text request with stream=false") from None


def _reply(response):
    if not 200 <= response.status < 300 or response.status in (202, 204, 205, 206):
        raise ResponsesProtocolError(f"Chat Completions endpoint returned HTTP {response.status}")
    headers = response.headers
    media = headers.get("Content-Type", "").partition(";")[0].strip(" \t").lower()
    if (len(headers.get_all("Content-Type", [])) != 1
            or len(headers.get_all("Content-Encoding", [])) > 1
            or headers.get("Content-Encoding", "identity").strip(" \t").lower() != "identity"
            or not re.fullmatch(r"application/(?:[a-z0-9!#$%&'*+.^_`|~-]+\+)?json", media)):
        raise ResponsesProtocolError("Expected a JSON Chat Completions reply")
    reply = ResponsesClient._direct_response(response)
    if type(reply) is not dict:
        raise ResponsesProtocolError("Expected a Chat Completions JSON object")
    return reply


class ChatCompletionsHTTPClient:
    """POST native text requests to an explicit API prefix, without redirects or retries."""

    def __init__(self, base_url, api_key=None, timeout=60):
        self._connection, self._host, self._port, self._path = _endpoint(base_url)
        if api_key is not None and (type(api_key) is not str or not re.fullmatch(r"[!-~]+", api_key)):
            raise ValueError("api_key must be a nonempty printable ASCII token")
        if type(timeout) not in (int, float) or not 0 < timeout <= TIMEOUT_MAX:
            raise ValueError("timeout must be a finite positive socket timeout")
        self._timeout = timeout
        self._api_key = api_key

    def create(self, native_request: dict) -> dict:
        """Return the entire decoded object; the adapter interprets native choices."""
        body = _body(native_request)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = "Bearer " + self._api_key
        try:
            with closing(self._connection(self._host, self._port, timeout=self._timeout)) as connection:
                connection.response_class = _ChatCompletionsHTTPResponse
                connection.request("POST", self._path, body=body, headers=headers)
                if isinstance(connection.sock, ssl.SSLSocket):
                    connection.sock.suppress_ragged_eofs = False
                with connection.getresponse() as response:
                    return _reply(response)
        except ResponsesProtocolError as error:
            failure = ResponsesProtocolError(str(error))
        except (OSError, http.client.HTTPException, ValueError, OverflowError):
            failure = ResponsesTransportError("Chat Completions connection failed; outcome unknown")
        raise failure
