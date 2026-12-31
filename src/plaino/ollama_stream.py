"""Explicit, synchronous text streaming over the Ollama /api/chat protocol."""

from collections.abc import Iterator
from dataclasses import dataclass
import http.client
import json
import sys
import threading
from urllib.parse import urlsplit
from uuid import uuid4

from .providers import ProviderCapabilities, UnsupportedCapability
from .responses import (ResponsesHTTPError, ResponsesProtocolError, ResponsesProviderError,
                        ResponsesTransportError, _ResponsesHTTPResponse)


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def _record(line: bytes) -> dict:
    try:
        record = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_object)
        json.dumps(record, allow_nan=False, ensure_ascii=False).encode("utf-8")
        if type(record) is not dict:
            raise ValueError
    except (ValueError, RecursionError):
        raise ResponsesProtocolError("Invalid Ollama JSON record") from None
    return record


def _usage(record: dict) -> dict:
    usage = {}
    for native, field in (("prompt_eval_count", "input_tokens"), ("eval_count", "output_tokens")):
        if native in record:
            count = record[native]
            if type(count) is not int or count < 0:
                raise ResponsesProtocolError("Invalid Ollama token count")
            usage[field] = count
    return usage


def _events(records: Iterator[dict]) -> Iterator[dict]:
    identity = "local:ollama:" + uuid4().hex
    item = identity + ":message"
    fragments = []
    model = None
    for record in records:
        evidence = {"response_id": identity, "provider_evidence": record}
        if "error" in record:
            raise ResponsesProviderError(event={**evidence, "type": "error"})
        done = record.get("done")
        reported = record.get("model")
        if (type(done) is not bool or type(reported) is not str or not reported.strip()
                or (model is not None and model != reported)):
            raise ResponsesProtocolError("Invalid Ollama completion or model")
        model = reported
        message = record.get("message")
        if type(message) is dict and message.get("role") == "assistant":
            if message.keys() - {"role", "content"} or type(message.get("content")) is not str:
                raise ResponsesProtocolError("Expected an Ollama assistant text message")
            text = message["content"]
        elif done and fragments and "message" not in record:
            text = ""
        else:
            raise ResponsesProtocolError("Expected an Ollama assistant text message")
        if not done and "done_reason" in record:
            raise ResponsesProtocolError("Premature Ollama completion reason")
        if done:
            reason = record.get("done_reason", "stop")
            if reason not in ("stop", "length") or (reason == "stop" and not (text or fragments)):
                raise ResponsesProtocolError("Invalid Ollama terminal record")
            usage = _usage(record)
        if text:
            fragments.append(text)
        if not done or text:
            yield {**evidence, "type": "response.output_text.delta", "delta": text,
                   "item_id": item, "output_index": 0, "content_index": 0}
        if not done:
            continue
        status = "completed" if reason == "stop" else "incomplete"
        response = {
            "id": identity, "status": status, "model": model, "usage": usage,
            "output": [{"type": "message", "id": item, "role": "assistant", "status": status,
                        "content": [{"type": "output_text", "text": "".join(fragments)}]}],
        }
        if status == "incomplete":
            response["incomplete_details"] = {"reason": reason}
        yield {**evidence, "type": "response." + status, "response": response}
        return
    raise ResponsesProtocolError("Ollama stream ended before completion")


@dataclass(frozen=True, slots=True)
class OllamaChatStream:
    """Send one text request when the returned iterator is first advanced."""

    endpoint: str
    timeout: float = 60
    max_request_bytes: int = 1_048_576
    max_line_bytes: int = 262_144
    max_response_bytes: int = 8_388_608

    capabilities = ProviderCapabilities(message_roles={"system", "user", "assistant"},
                                        streaming=True, instructions=True, usage=True)

    def __post_init__(self):
        if type(self.timeout) not in (int, float) or not 0 < self.timeout <= threading.TIMEOUT_MAX:
            raise ValueError("timeout must be finite and positive")
        for limit in (self.max_request_bytes, self.max_line_bytes, self.max_response_bytes):
            if type(limit) is not int or not 0 < limit < sys.maxsize:
                raise ValueError("byte limits must be positive integers")
        try:
            if type(self.endpoint) is not str or any(
                not 33 <= ord(char) <= 126 or char in "?#\\" for char in self.endpoint
            ):
                raise ValueError
            url = urlsplit(self.endpoint)
            if (url.scheme not in ("http", "https") or not url.hostname or url.port == 0
                    or url.username is not None or url.netloc.endswith(":")
                    or url.path not in ("", "/", "/api/chat")):
                raise ValueError
        except ValueError:
            raise ValueError("Expected an HTTP(S) origin or /api/chat URL without credentials") from None

    def require(self, required: ProviderCapabilities) -> None:
        self.capabilities.require(required)

    def _prepare(self, payload: dict) -> tuple[dict, bytes]:
        if type(payload) is not dict or type(payload.get("model")) is not str:
            raise ValueError("Expected a request with a model")
        model = payload["model"]
        if len(model) > self.max_request_bytes or not model.strip():
            raise ValueError("Invalid Ollama model")
        if "previous_response_id" in payload:
            raise UnsupportedCapability("previous_response_id")
        if "tools" in payload:
            raise UnsupportedCapability("function_calls")
        if len(payload) > 4 or payload.keys() - {"model", "input", "instructions", "stream"}:
            raise UnsupportedCapability("request_field")
        if payload.get("stream", True) is not True:
            raise UnsupportedCapability("non_streaming")
        inputs = payload.get("input")
        if type(inputs) is str:
            inputs = [{"role": "user", "content": inputs}]
        if type(inputs) is not list or not inputs:
            raise ValueError("Expected text or a nonempty message list")
        body = bytearray()

        def write(data):
            if len(body) + len(data) > self.max_request_bytes:
                raise ValueError("Ollama request exceeds byte limit")
            body.extend(data)

        def string(value):
            if len(value) > self.max_request_bytes - len(body):
                raise ValueError("Ollama request exceeds byte limit")
            try:
                write(json.dumps(value, ensure_ascii=False).encode("utf-8"))
            except UnicodeError:
                raise ValueError("Ollama request requires Unicode scalar text") from None

        write(b'{"model":')
        string(model)
        write(b',"messages":[')

        def append(role, content):
            if type(role) is not str or role not in self.capabilities.message_roles:
                raise UnsupportedCapability("message_roles")
            if type(content) is not str:
                raise UnsupportedCapability("content_type")
            if body.endswith(b"}"):
                write(b",")
            write(b'{"role":')
            string(role)
            write(b',"content":')
            string(content)
            write(b"}")

        if "instructions" in payload:
            append("system", payload["instructions"])
        messages = []
        for message in inputs:
            if (type(message) is not dict or len(message) > 3 or message.get("type", "message") != "message"
                    or message.keys() - {"type", "role", "content"}):
                raise UnsupportedCapability("input_type")
            content = message.get("content")
            detached = message.copy()
            if type(content) is list and content:
                characters = 0
                for part in content:
                    if (type(part) is not dict or part.keys() != {"type", "text"}
                            or part["type"] != "input_text" or type(part["text"]) is not str):
                        raise UnsupportedCapability("content_type")
                    characters += len(part["text"])
                    if characters > self.max_request_bytes:
                        raise ValueError("Ollama request exceeds byte limit")
                detached["content"] = [part.copy() for part in content]
                content = "".join(part["text"] for part in content)
            append(message.get("role"), content)
            messages.append(detached)
        write(b'],"stream":true}')
        request = payload.copy()
        if type(request["input"]) is list:
            request["input"] = messages
        return request, bytes(body)

    def validate_request(self, payload: dict, *, streaming: bool = True) -> dict:
        """Admit and detach the public request without opening a connection."""
        if streaming is not True:
            raise UnsupportedCapability("non_streaming")
        return self._prepare(payload)[0]

    def stream(self, payload: dict) -> Iterator[dict]:
        return self._post(self._prepare(payload)[1])

    def _records(self, response: http.client.HTTPResponse) -> Iterator[dict]:
        remaining = self.max_response_bytes
        while True:
            line = response.readline(min(remaining, self.max_line_bytes) + 1)
            if not line:
                return
            remaining -= len(line)
            if remaining < 0 or len(line) > self.max_line_bytes:
                raise ResponsesProtocolError("Ollama stream exceeds byte limit")
            if not line.endswith(b"\n"):
                raise ResponsesProtocolError("Unterminated Ollama record")
            yield _record(line)

    def _post(self, body: bytes) -> Iterator[dict]:
        url = urlsplit(self.endpoint)
        transport = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        connection = transport(url.hostname, url.port, timeout=self.timeout)
        connection.response_class = _ResponsesHTTPResponse
        try:
            connection.request("POST", "/api/chat", body=body, headers={
                "Content-Type": "application/json", "Accept": "application/x-ndjson",
            })
            with connection.getresponse() as response:
                if response.status != 200:
                    raise ResponsesHTTPError(response.status, response.read(min(65536, self.max_response_bytes)))
                if response.headers.get_content_type() != "application/x-ndjson":
                    raise ResponsesProtocolError("Expected an Ollama NDJSON stream")
                yield from _events(self._records(response))
        except (OSError, http.client.HTTPException):
            raise ResponsesTransportError("Ollama stream interrupted; outcome unknown") from None
        finally:
            connection.close()
