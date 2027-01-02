"""Local disposition of an observed, tool-free direct model failure."""

from dataclasses import dataclass
from datetime import datetime
from functools import partial
from hashlib import sha256
import json
import re

from .cohere_chat import CohereChatProvider, _decode as _decode_cohere
from .generate_content import GenerateContentProvider
from .providers import _snapshot
from .session import TurnError, _reported_usage
from .store import TurnStore


@dataclass(frozen=True, slots=True)
class DirectFailureReview:
    """Detached identities, bounded read window and fingerprint of the original turn."""

    session_id: str
    turn_id: str
    effect_id: str
    call_id: str
    provider_id: str
    provider_status: str
    limit: int
    max_effects: int
    max_bytes: int
    after_id: int
    upper_id: int
    fingerprint: str


def _identifier(name: str, value: object) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    value.encode("utf-8", errors="strict")


def _ordinary_request(request: dict) -> bool:
    messages = request.get("input")
    return (
        request.keys() <= {"model", "input", "instructions"}
        and isinstance(request.get("model"), str) and bool(request["model"].strip())
        and isinstance(request.get("instructions", ""), str)
        and isinstance(messages, list) and bool(messages)
        and all(isinstance(item, dict) and item.keys() == {"role", "content"}
                and item["role"] in ("user", "assistant") and isinstance(item["content"], str)
                for item in messages)
        and messages[-1]["role"] == "user"
    )


def _structured_error(error: object) -> bool:
    if not isinstance(error, dict):
        return False
    fields = error.keys() & {"code", "type", "message"}
    return any(isinstance(error[key], str) and error[key].strip() for key in fields)


def _observed_response(turn: dict, effect_id: str, status: str, adapter) -> dict:
    if (turn["status"] != "proposed" or turn["response"] is not None
            or not _ordinary_request(turn["request"]) or len(turn["effects"]) != 1):
        raise ValueError("expected an unpublished tool-free direct turn with one attempt")
    effect = turn["effects"][0]
    call_id = f"{turn['turn_id']}:model:0"
    expected = {"type": "model_request", "name": "responses.create",
                "call_id": call_id, "arguments": turn["request"]}
    if (effect["effect_id"] != effect_id or effect["status"] != "observed"
            or effect["call_id"] != call_id or effect["tool_call"] != expected):
        raise ValueError("expected the matching observed responses.create attempt")
    result = effect["result"]
    if (result.keys() != {"type", "response"} or result["type"] != "model_response"
            or not isinstance(result["response"], dict)):
        raise ValueError("expected a model response observation")
    response = result["response"]
    _identifier("provider_id", response.get("id"))
    if status == "incomplete":
        _validate_cutoff(turn["request"], response, adapter)
    elif (status != "failed" or response.get("status") != "failed" or response.get("output") != []
          or not _structured_error(response.get("error"))):
        raise ValueError("expected a failed response with empty output and a structured error")
    return response


def _options(values, required=(), **rules):
    return isinstance(values, dict) and set(required) <= values.keys() <= rules.keys() and all(
        values[key] in rule if isinstance(rule, tuple) else rule(values[key])
        for key, rule in rules.items() if key in values)


def _counts(values, pairs=()):
    if (not isinstance(values, dict)
            or any(value is not None and (type(value) is not int or value < 0) for value in values.values())
            or any(values.get(lower) is not None and values.get(upper) is not None and values[lower] > values[upper] for lower, upper in pairs)):
        raise ValueError("invalid or contradictory token counts")


def _native_cutoff(request: dict, response: dict, adapter) -> None:
    if type(adapter) not in (GenerateContentProvider, CohereChatProvider):
        raise ValueError("expected independently verified nonstreaming native attempt")
    adapter.validate_request(request)
    raw = _snapshot(response.get("provider_evidence"), adapter._result_limits)
    if not isinstance(raw, dict) or not isinstance(raw.get("metadata", {}), dict):
        raise ValueError("expected native response evidence")
    if type(adapter) is GenerateContentProvider:
        projected = adapter._decode(raw)
        candidate, usage = raw["candidates"][0], raw.get("usageMetadata", {})
        if (raw.keys() - {"responseId", "modelVersion", "candidates", "usageMetadata", "promptFeedback", "createTime", "metadata", "error"}
                or candidate.keys() - {"index", "finishReason", "content", "safetyRatings", "blocked", "finishMessage", "citationMetadata", "avgLogprobs", "tokenCount"}
                or raw.get("promptFeedback", {}).keys() - {"safetyRatings", "blocked", "blockReasonMessage"}
                or not isinstance(candidate.get("finishMessage", ""), str)
                or candidate.get("citationMetadata", {}) not in ({}, {"citationSources": []})
                or type(candidate.get("avgLogprobs", 0)) not in (int, float) or candidate.get("avgLogprobs", 0) > 0
                or type(candidate.get("tokenCount", 0)) is not int or candidate.get("tokenCount", 0) < 0
                or usage.keys() - {"promptTokenCount", "candidatesTokenCount", "cachedContentTokenCount", "totalTokenCount", "thoughtsTokenCount"}):
            raise ValueError("unsupported native cutoff fields")
        if "createTime" in raw and (not isinstance(raw["createTime"], str)
                or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])", raw["createTime"])
                or datetime.fromisoformat(raw["createTime"]).tzinfo is None):
            raise ValueError("invalid native timestamp")
        _counts(usage, [("cachedContentTokenCount", "promptTokenCount"), *((name, "totalTokenCount") for name in usage if name != "totalTokenCount")])
        for rating in candidate.get("safetyRatings", []) + raw.get("promptFeedback", {}).get("safetyRatings", []):
            if not _options(rating, blocked=(False,),
                    category=("HARM_CATEGORY_UNSPECIFIED", "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT", "HARM_CATEGORY_CIVIC_INTEGRITY"),
                    probability=("HARM_PROBABILITY_UNSPECIFIED", "NEGLIGIBLE", "LOW", "MEDIUM", "HIGH"),
                    severity=("HARM_SEVERITY_UNSPECIFIED", "HARM_SEVERITY_NEGLIGIBLE", "HARM_SEVERITY_LOW", "HARM_SEVERITY_MEDIUM", "HARM_SEVERITY_HIGH"),
                    probabilityScore=lambda value: type(value) in (int, float) and 0 <= value <= 1,
                    severityScore=lambda value: type(value) in (int, float) and 0 <= value <= 1):
                raise ValueError("unsupported safety rating")
    else:
        projected = _decode_cohere(raw)
        if (raw.keys() - {"id", "finish_reason", "message", "usage", "metadata", "error", "logprobs"}
                or raw["message"].get("citations") not in (None, []) or raw.get("logprobs") not in (None, [])
                or (raw.get("usage") or {}).keys() - {"tokens", "billed_units"}):
            raise ValueError("unsupported native cutoff fields")
        for group in (raw.get("usage") or {}).values():
            _counts(group)
            if group.keys() - {"input_tokens", "output_tokens"}:
                raise ValueError("unsupported native usage")
    if response != projected:
        raise ValueError("native observation does not match the adapter projection")


def _validate_cutoff(request: dict, response: dict, adapter) -> None:
    if (response.get("status") != "incomplete" or not isinstance(response.get("output"), list)
            or response.get("incomplete_details") not in ({"reason": "max_output_tokens"}, {"reason": "MAX_TOKENS"})):
        raise ValueError("expected an incomplete response with an explicit token limit")
    try:
        counts = _reported_usage(response, include_usage_details=True)
    except TurnError as error:
        raise ValueError("invalid token usage in cutoff response") from error
    if response["incomplete_details"]["reason"] == "MAX_TOKENS":
        return _native_cutoff(request, response, adapter)
    def number(low, high):
        return lambda value: value is None or type(value) in (int, float) and low <= value <= high

    options = {key: value for key, value in response.items() if key not in ("id", "status", "output", "incomplete_details", "usage")}
    if response.get("stream") is not False or adapter is not None or not _options(options, stream=(False,),
            object=("response",), response_id=(response["id"],), tools=(None, []), tool_calls=(None, []), tool_choice=(None, "auto", "none"),
            **dict.fromkeys(("error", "previous_response_id", "completed_at", "conversation", "required_action", "prompt"), (None,)),
            **dict.fromkeys(("store", "background", "parallel_tool_calls"), lambda value: type(value) is bool),
            **dict.fromkeys(("instructions", "user", "prompt_cache_key", "safety_identifier", "system_fingerprint"),
                            lambda value: value is None or isinstance(value, str)),
            metadata=lambda value: value is None or isinstance(value, dict), billing=(None, {"payer": "developer"}, {"payer": "system"}),
            created_at=lambda value: value is None or type(value) in (int, float) and 0 <= value < float("inf"),
            model=lambda value: isinstance(value, str) and bool(value.strip()), max_output_tokens=lambda value: type(value) is int and value > 0,
            max_tool_calls=lambda value: value is None or type(value) is int and value > 0,
            top_logprobs=lambda value: value is None or type(value) is int and 0 <= value <= 20,
            temperature=number(0, 2), top_p=number(0, 1), frequency_penalty=number(-2, 2), presence_penalty=number(-2, 2),
            truncation=(None, "auto", "disabled"), service_tier=(None, "auto", "default", "flex", "scale", "priority"),
            prompt_cache_retention=(None, "in_memory", "24h"),
            reasoning=lambda value: value is None or _options(value, effort=(None, "none", "minimal", "low", "medium", "high", "xhigh"), summary=(None, "auto", "concise", "detailed")),
            text=lambda value: _options(value, format=({"type": "text"},), verbosity=(None, "low", "medium", "high"))):
        raise ValueError("unsupported or conflicting direct cutoff fields")
    usage = response.get("usage") or {}
    if (usage.keys() - {"input_tokens", "output_tokens", "total_tokens", "input_tokens_details", "output_tokens_details"}
            or (usage.get("input_tokens_details") or {}).keys() - {"cached_tokens"}
            or (usage.get("output_tokens_details") or {}).keys() - {"reasoning_tokens"}):
        raise ValueError("unsupported usage fields")
    _counts({**counts, "limit": response.get("max_output_tokens")}, [("output_tokens", "limit"), ("cached_tokens", "input_tokens"),
            ("reasoning_tokens", "output_tokens"), *((name, "total_tokens") for name in counts if name != "total_tokens")])
    _validate_partial_text(response["output"], response["id"])


def _text_metadata(values, **rules):
    return isinstance(values, list) and all(_options(entry, rules.keys(), **rules) for entry in values)


def _citation(entry, length):
    if not isinstance(entry, dict) or not isinstance(entry.get("type"), str):
        return False
    fields = {"file_path": {"file_id"}, "file_citation": {"file_id", "filename"}, "url_citation": {"title", "url"},
              "container_file_citation": {"container_id", "file_id", "filename"}}.get(entry["type"])
    if not fields or not all(isinstance(entry.get(key), str) and entry[key].strip() for key in fields):
        return False
    if entry["type"] in ("file_citation", "file_path"):
        return entry.keys() == fields | {"type", "index"} and type(entry["index"]) is int and entry["index"] >= 0
    start, end = entry.get("start_index"), entry.get("end_index")
    return (entry.keys() == fields | {"type", "start_index", "end_index"}
            and type(start) is int and type(end) is int and 0 <= start < end <= length)


def _validate_partial_text(output: list, provider_id: str) -> None:
    score = {"token": lambda value: isinstance(value, str), "logprob": lambda value: type(value) in (int, float) and value <= 0,
             "bytes": lambda value: isinstance(value, list) and all(type(number) is int and 0 <= number <= 255 for number in value)}
    message_ids = set()
    for item in output:
        if (not _options(item, ("type", "role", "status", "content"), type=("message",), role=("assistant",), status=("incomplete",),
                id=lambda value: isinstance(value, str) and bool(value.strip()), response_id=(provider_id,),
                phase=(None, "commentary", "final_answer"), content=lambda value: isinstance(value, list) and bool(value))):
            raise ValueError("expected only incomplete assistant messages")
        if item.get("id") is not None and item["id"] in message_ids:
            raise ValueError("duplicate message id")
        message_ids.add(item.get("id"))
        for part in item["content"]:
            if (not _options(part, ("type", "text"), type=("output_text",), text=lambda value: isinstance(value, str),
                    status=("incomplete",), response_id=(provider_id,),
                    annotations=lambda values: isinstance(values, list) and all(_citation(entry, len(part["text"])) for entry in values),
                    logprobs=lambda values: _text_metadata(values, **score,
                        top_logprobs=lambda entries: _text_metadata(entries, **score)))):
                raise ValueError("expected only structured incomplete assistant text")


def _inspect_direct(
    provider_status: str, store: TurnStore, *, session_id: str, turn_id: str, effect_id: str,
    limit: int, max_effects: int, max_bytes: int, after_id: int = 0,
    upper_id: int | None = None,
    native_attempts=None,
) -> DirectFailureReview:
    """Inspect one recovery page without publishing, replaying or returning private text."""
    _identifier("session_id", session_id)
    _identifier("turn_id", turn_id)
    _identifier("effect_id", effect_id)
    page = store.recovery_page(session_id, limit=limit, max_effects=max_effects,
                               max_bytes=max_bytes, after_id=after_id, upper_id=upper_id)
    matches = [row for row in page["rows"]
               if row["session_id"] == session_id and row["turn_id"] == turn_id]
    if len(matches) != 1:
        raise ValueError("expected one matching turn in the recovery page")
    turn = matches[0]
    adapter = None if native_attempts is None else native_attempts.get((session_id, turn_id, effect_id))
    response = _observed_response(turn, effect_id, provider_status, adapter)
    window = (limit, max_effects, max_bytes, after_id, page["upper_id"])
    encoded = json.dumps((window, turn), sort_keys=True, allow_nan=False,
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return DirectFailureReview(session_id, turn_id, effect_id, turn["effects"][0]["call_id"],
                               response["id"], response["status"], *window, sha256(encoded).hexdigest())


inspect_direct_failure = partial(_inspect_direct, "failed")
inspect_direct_cutoff = partial(_inspect_direct, "incomplete")


def acknowledge_direct_failure(
    store: TurnStore, review: DirectFailureReview, *, actor: str, decision: str,
    native_attempts=None,
) -> dict:
    """Recheck under caller serialization and publish only a local host disposition."""
    if type(review) is not DirectFailureReview:
        raise TypeError("expected a DirectFailureReview")
    _identifier("actor", actor)
    if type(decision) is not str or decision != "allow_new_turn":
        raise ValueError("expected explicit allow_new_turn decision")
    current = _inspect_direct(
        review.provider_status, store, session_id=review.session_id, turn_id=review.turn_id, effect_id=review.effect_id,
        limit=review.limit, max_effects=review.max_effects, max_bytes=review.max_bytes,
        after_id=review.after_id, upper_id=review.upper_id, native_attempts=native_attempts,
    )
    if current != review:
        raise ValueError("reviewed direct failure facts changed")
    return store.publish_turn(current.turn_id, {
        "schema": "plaino.session.turn/1", "messages": [],
        "host_reconciliation": {
            "actor": actor, "decision": decision, "effect_id": current.effect_id,
            "provider_id": current.provider_id, "provider_status": current.provider_status,
        },
    })
