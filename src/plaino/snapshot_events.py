"""Expose one direct Responses receipt to a closeable event consumer."""

from collections.abc import Generator

from .providers import ResponsesProvider, UnsupportedCapability, _identifier, _remote_observation
from .responses import ResponsesProtocolError, ResponsesProviderError


def _check_input(inputs):
    if isinstance(inputs, str):
        inputs = [{"content": inputs}]
    usable = False
    for item in inputs:
        if item.get("type", "message") != "message" or item.keys() - {"type", "role", "content"}:
            raise UnsupportedCapability("text_input")
        content = item.get("content")
        if isinstance(content, str):
            usable |= bool(content.strip())
            continue
        if not isinstance(content, list) or not content:
            raise UnsupportedCapability("text_input")
        for part in content:
            if (not isinstance(part, dict) or part.keys() != {"type", "text"}
                    or part["type"] != "input_text" or not isinstance(part["text"], str)):
                raise UnsupportedCapability("text_input")
            usable |= bool(part["text"].strip())
    if not usable:
        raise UnsupportedCapability("text_input")


def _check_completed_parts(value, response_id):
    if isinstance(value, list):
        for part in value:
            _check_completed_parts(part, response_id)
    elif isinstance(value, dict):
        if "response_id" in value and value["response_id"] != response_id:
            raise ResponsesProtocolError("Conflicting response link")
        if "status" in value and value["status"] != "completed":
            raise ResponsesProtocolError("Unfinished response output")
        for field in ("output", "content", "summary"):
            _check_completed_parts(value.get(field), response_id)


def _check_answer(output):
    seen = set()
    answered = False
    for item in output:
        if not isinstance(item, dict) or _identifier(item.get("id")) in seen:
            raise ResponsesProtocolError("Expected distinct identified output items")
        seen.add(item["id"])
        if item.get("type") == "reasoning":
            continue
        if (item.get("type") != "message" or item.get("role") != "assistant"
                or item.get("status") != "completed" or not isinstance(item.get("content"), list)):
            raise ResponsesProtocolError("Expected a completed assistant message")
        for part in item["content"]:
            if not isinstance(part, dict) or part.get("type") not in ("output_text", "refusal"):
                raise ResponsesProtocolError("Unsupported assistant content")
            text = part.get("text" if part["type"] == "output_text" else "refusal")
            if not isinstance(text, str):
                raise ResponsesProtocolError("Invalid assistant content")
            answered |= bool(text.strip())
    if not answered:
        raise ResponsesProtocolError("Missing usable assistant text or refusal")


class SnapshotEvents:
    """Adapt an explicit direct provider, without declaring native streaming."""

    def __init__(self, provider: ResponsesProvider):
        if not isinstance(provider, ResponsesProvider) or not callable(provider.create):
            raise TypeError("provider must be a ResponsesProvider with create(payload)")
        self._provider = provider

    def stream(self, payload: dict) -> Generator[dict, None, None]:
        """Detach a text request now; submit once when the reader is advanced."""
        if type(payload) is not dict:
            raise TypeError("payload must be a dict")
        if payload.get("stream", True) is not True:
            raise ValueError("stream conflicts with the requested event interface")
        if any(key not in ("model", "instructions", "input", "stream") for key in payload):
            raise UnsupportedCapability("request_field")
        request = self._provider.validate_request({**payload, "stream": False})
        _check_input(request["input"])
        return self._read(request)

    def _read(self, request):
        provider_failed = False
        try:
            native = self._provider.create(request)
        except ResponsesProviderError as failure:
            if not isinstance(failure.response, dict):
                raise ResponsesProtocolError("Unidentified provider failure") from failure
            native = failure.response
            provider_failed = True
        response = _remote_observation(native, self._provider.snapshot_limits)
        if response.get("previous_response_id") is not None:
            raise ResponsesProtocolError("Unexpected response parent")
        status = response.get("status")
        if provider_failed and status not in ("failed", "cancelled"):
            raise ResponsesProtocolError("Unidentified provider failure")
        _identifier(response.get("id"))
        if status not in ("completed", "incomplete", "queued", "in_progress", "failed", "cancelled"):
            raise ResponsesProtocolError("Unknown response status")
        if status not in ("failed", "cancelled") and response.get("error") is not None:
            raise ResponsesProtocolError("Response status conflicts with provider error")
        if (status in ("completed", "incomplete") or "output" in response) and not isinstance(
            response.get("output"), list
        ):
            raise ResponsesProtocolError("Expected a response output array")
        if status == "completed":
            if response.get("incomplete_details") is not None:
                raise ResponsesProtocolError("Completed response reports incomplete details")
            _check_completed_parts(response, response["id"])
            _check_answer(response["output"])
        yield {
            "type": f"response.{status}", "response": response,
            "plaino_transport": {"operation": "responses.create", "stream": False},
        }
