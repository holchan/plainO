"""Use one verified Responses parent in place of a direct turn's text history."""

from copy import deepcopy
from threading import Lock

from .providers import ProviderCapabilities, ResponsesProvider
from .responses import ResponsesProtocolError
from .session import prepare_conversation_history
from .store import TurnStore


def _same(actual, expected) -> bool:
    """Compare JSON without equating booleans, integers and floats."""
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return (all(type(key) is str for key in actual) and actual.keys() == expected.keys()
                and all(_same(actual[key], value) for key, value in expected.items()))
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            _same(value, reference) for value, reference in zip(actual, expected)
        )
    return actual == expected


def _prior_input(request: dict, model: str) -> list[dict]:
    messages = request.get("input")
    if (request.keys() - {"model", "input", "instructions"} or request.get("model") != model
            or type(request.get("instructions", "")) is not str
            or type(messages) is not list or not messages):
        raise ValueError("Expected an ordinary direct request for the selected model")
    for message in messages:
        if (type(message) is not dict or message.keys() != {"role", "content"}
                or message["role"] not in ("user", "assistant") or type(message["content"]) is not str):
            raise ValueError("Expected only user and assistant text in the prior request")
    if messages[-1]["role"] != "user":
        raise ValueError("The prior request must end with a user message")
    return messages


def _answer(response: dict, response_id: str) -> dict:
    output = response.get("output")
    if (response.get("id") != response_id or response.get("status") != "completed"
            or response.get("incomplete_details") is not None
            or response.get("error") is not None or type(output) is not list or len(output) != 1):
        raise ValueError("Expected the selected completed response with one answer")
    message = output[0]
    if (type(message) is not dict or message.get("type") != "message"
            or message.get("role") != "assistant" or message.get("status", "completed") != "completed"):
        raise ValueError("Expected a completed assistant message")
    parts = message.get("content")
    if type(parts) is not list or not parts or any(
        type(part) is not dict or part.get("type") != "output_text" or type(part.get("text")) is not str
        for part in parts
    ):
        raise ValueError("Expected only assistant output text")
    return {"role": "assistant", "content": "".join(part["text"] for part in parts)}


def _published_prefix(turn: dict, model: str, response_id: str) -> tuple[list[dict], dict]:
    request = turn["request"]
    messages = _prior_input(request, model)
    if turn["status"] != "published" or len(turn["effects"]) != 1:
        raise ValueError("Expected a published turn with one model attempt")
    effect = turn["effects"][0]
    call_id = f"{turn['turn_id']}:model:0"
    expected = {"type": "model_request", "name": "responses.create", "call_id": call_id,
                "arguments": request}
    if (effect["status"] != "observed" or effect["call_id"] != call_id
            or not _same(effect["tool_call"], expected)):
        raise ValueError("Model attempt does not match the direct proposal")
    result = effect["result"]
    if (result.keys() != {"type", "response"} or result["type"] != "model_response"
            or type(result["response"]) is not dict):
        raise ValueError("Expected an observed model response")
    response = result["response"]
    if response.get("stream") is not False:
        raise ValueError("Expected an explicit nonstreaming receipt from the trusted service")
    answer = _answer(response, response_id)
    publication = turn["response"]
    telemetry = publication.get("telemetry")
    if (publication.get("schema") != "plaino.session.turn/1"
            or not _same(publication.get("responses"), [response])
            or not _same(publication.get("output"), response["output"])
            or not _same(publication.get("messages"), [messages[-1], answer])
            or type(telemetry) is not dict or telemetry.get("model") != model
            or telemetry.get("status") != "completed" or telemetry.get("response_ids") != [response_id]
            or not _same(telemetry.get("response_count"), 1) or not _same(telemetry.get("tool_calls"), 0)):
        raise ValueError("Publication does not match the observed direct exchange")
    return [*messages, answer], response


class _ParentTurn:
    """Inspect detached requests; consume this mapping on the first create attempt."""

    def __init__(self, provider: ResponsesProvider, logical: dict, native: dict):
        self._provider = provider
        self._logical = logical
        self._native = native
        self._lock = Lock()
        self._spent = False

    def __copy__(self):
        return self

    @property
    def logical_request(self) -> dict:
        return deepcopy(self._logical)

    @property
    def native_request(self) -> dict:
        return deepcopy(self._native)

    def create(self, payload: dict) -> dict:
        with self._lock:
            if self._spent:
                raise ValueError("Parent turn already spent")
            self._spent = True
        if not _same(payload, self._logical):
            raise ValueError("Request differs from the approved parent turn")
        return self._provider.create(self.native_request)


def prepare_parent_turn(
    store: TurnStore, provider: ResponsesProvider, *, session_id: str, turn_id: str,
    response_id: str, user_input: str, model: str, instructions: str | None,
    limit: int, max_effects: int, max_bytes: int, after_id: int = 0,
    independent_session: bool = False,
) -> _ParentTurn:
    """Inspect a trusted parent once, without submitting work or writing the journal.

    Serialize this session through TurnRunner.run. The caller confirms the original
    account, a faithful stream flag echo, full server history coverage and
    non-inheritance of old instructions. Set independent_session only after
    establishing that this tool-free question has no external dependencies.
    It requires the complete session in one recovery page from zero.
    """
    if type(independent_session) is not bool:
        raise TypeError("independent_session must be a boolean")
    if independent_session and after_id != 0:
        raise ValueError("Independent preparation requires after_id=0")
    if not isinstance(provider, ResponsesProvider):
        raise TypeError("Expected a ResponsesProvider")
    for name, value in (("session_id", session_id), ("turn_id", turn_id),
                        ("response_id", response_id), ("model", model)):
        if type(value) is not str or not value.strip():
            raise ValueError(f"{name} must be a nonblank string")
    if type(user_input) is not str or (instructions is not None and type(instructions) is not str):
        raise TypeError("Expected user text and optional instruction text")
    provider.require(ProviderCapabilities(outcome_inspection=True))
    fresh = {"role": "user", "content": user_input}
    current = {"model": model}
    if instructions is not None:
        current["instructions"] = instructions
    native = provider.validate_request({**current, "previous_response_id": response_id, "input": [fresh]})
    page = store.recovery_page(session_id, limit=limit, max_effects=max_effects,
                               max_bytes=max_bytes, after_id=after_id)
    rows = page["rows"]
    if (not page["exhausted"] or not rows or rows[-1]["id"] != page["upper_id"]
            or rows[-1]["turn_id"] != turn_id or any(row["session_id"] != session_id for row in rows)):
        raise ValueError("Recovery page must reach the named latest turn")
    prefix, response = _published_prefix(rows[-1], model, response_id)
    if independent_session:
        attempts_resolved = all(effect["status"] == "observed" for row in rows for effect in row["effects"])
    else:
        pending = store.unobserved_page(limit=max_effects, max_metadata_bytes=max_bytes)
        attempts_resolved = pending["exhausted"] and all(
            row["session_id"] != session_id for row in pending["rows"]
        )
    if not attempts_resolved:
        raise ValueError("Cannot rule out unresolved attempts in the selected session")
    history = store.message_page(session_id, limit=len(prefix), max_bytes=max_bytes)
    if not history["exhausted"] or not _same(prepare_conversation_history(history["rows"]), prefix):
        raise ValueError("Parent does not cover the current conversation history")
    readback = provider.inspect_response(response_id)
    if (readback.get("id") != response_id or readback.get("status") != "completed"
            or readback.get("incomplete_details") is not None
            or ("stream" in readback and readback["stream"] is not False)
            or ("previous_response_id" in readback
                and not _same(readback["previous_response_id"], response.get("previous_response_id")))
            or readback.get("error") is not None or not _same(readback.get("output"), response["output"])):
        raise ResponsesProtocolError("Parent readback does not match the saved response")
    return _ParentTurn(provider, {**current, "input": [*prefix, fresh]}, native)
