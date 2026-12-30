"""Direct synchronous Responses turns with explicit dispatch and retained evidence."""

from __future__ import annotations

import inspect
import json
import math
import threading
import time
import types
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import partial
from typing import Any, Literal, Protocol

from .authority import Authority
from .cancellation import CancellationRequested
from .context import ContextItem, Passage, Source
from .context_budget import ContextPlan, OptionalEvidence
from .context_request import PreparedContextRequest
from .conversation_context import (
    ConversationBinding, PreparedConversationContext, prepare_conversation_context,
)


class ToolObservations:
    """Caller-owned bridge for ToolRegistry(observe=...) and TurnRunner.

    Use one bridge per serialized runner/registry pair. Terminal facts are
    detached from handler data; missing facts never imply successful dispatch.
    """

    def __init__(self):
        self._events: list[dict] = []

    def __call__(self, observation: dict) -> None:
        self._events.append(_snapshot(observation))

    def events(self) -> list[dict]:
        return _snapshot(self._events)


def _scalar_string(value: str) -> None:
    if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        raise ValueError("strings must contain only Unicode scalar values") from None


def _identifier(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string") from None
    _scalar_string(value)


def _snapshot(value: Any, max_chars: int | None = None) -> Any:
    """Validate JSON without coercing caller-owned objects, then detach it."""
    nodes, chars = 0, 0

    def validate(item, depth=0):
        nonlocal nodes, chars
        nodes += 1
        if max_chars is not None:
            if depth > 64 or nodes > 200_000:
                raise ValueError("submission exceeds structure budget")
            if type(item) is str:
                chars += len(item)
            if chars > max_chars or (type(item) is int and item.bit_length() > max_chars * 4):
                raise ValueError("submission exceeds character budget")
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise ValueError("JSON object keys must be strings")
            for key, child in item.items():
                validate(key, depth + 1)
                validate(child, depth + 1)
        elif type(item) is list:
            for child in item:
                validate(child, depth + 1)
        elif type(item) is str:
            _scalar_string(item)
        elif type(item) not in (int, float, bool, type(None)):
            raise ValueError("unsupported JSON value")

    validate(value)
    encoded = json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    if max_chars is not None and len(encoded) > max_chars:
        raise ValueError("submission exceeds character budget")
    return json.loads(encoded)


_CONTEXT_PROPOSAL = "plaino.session.proposal/1"
_CONTEXT_RECONCILIATION = "plaino.session.reconciliation/1"


def _prepare_submission(prepared_context, authority, session_id, user_input, model,
                        instructions, max_chars):
    """Capture and check the prerequisite contract before any operational I/O."""
    if prepared_context is None:
        if authority is not None:
            raise ValueError("authority requires prepared_context")
        return None
    if not isinstance(prepared_context, PreparedConversationContext):
        raise TypeError("prepared_context must be PreparedConversationContext")
    if not isinstance(authority, Authority):
        raise TypeError("prepared_context requires the current Authority snapshot")
    if instructions is not None:
        raise ValueError("instructions and prepared_context are mutually exclusive")
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_context_chars must be a positive integer")
    binding = prepared_context.binding
    if (not isinstance(binding, ConversationBinding)
            or not isinstance(prepared_context.request, PreparedContextRequest)
            or not isinstance(prepared_context.plan, ContextPlan)):
        raise TypeError("invalid prepared context contract")
    if (binding.session_scope != session_id or binding.project_scope != authority.scope
            or binding.authority_revision != authority.revision):
        raise ValueError("prepared context binding is stale or mismatched; prepare again")
    items, origins = prepared_context.plan.items, prepared_context.origins
    if (type(items) is not tuple or type(origins) is not tuple or not items
            or len(items) > 4096 or len(origins) != len(items)):
        raise ValueError("invalid prepared context items")
    text_chars = 0
    groups = {name: [] for name in ("governing", "selected", "required_effect", "recent", "current_input")}
    for item, origin in zip(items, origins, strict=True):
        if (not isinstance(item, ContextItem) or not isinstance(item.passage, Passage)
                or not isinstance(item.passage.source, Source)
                or type(origin) is not str or origin not in groups):
            raise ValueError("invalid prepared context item")
        text_chars += len(item.passage.text)
        if text_chars > max_chars:
            raise ValueError("submission exceeds character budget")
        groups[origin].append(item.passage)
    if (len(groups["current_input"]) != 1 or groups["current_input"][0].text != user_input
            or groups["current_input"][0] in groups["recent"]):
        raise ValueError("prepared context must contain the submitted current input exactly once")
    # Reuse the prerequisite's validators and exact framing. Modified payloads,
    # provenance, roles, order, and same-revision foreign rules cannot slip in.
    request = _snapshot(prepared_context.request.payload, max_chars)
    rebuilt = prepare_conversation_context(
        binding, authority=authority, current_input=groups["current_input"][0], model=model,
        recent=groups["recent"], required_effects=groups["required_effect"],
        selected=(OptionalEvidence(passage) for passage in groups["selected"]),
        max_items=4096, max_bytes=max_chars, max_request_bytes=max_chars,
    )
    if (rebuilt.request.payload != request or rebuilt.plan.items != items
            or rebuilt.origins != origins
            or rebuilt.request.provenance != prepared_context.request.provenance):
        raise ValueError("prepared context changed or mismatched; prepare again")
    provenance = []
    for entry in rebuilt.request.provenance:
        value = asdict(entry)
        value["request_path"] = list(entry.request_path)
        provenance.append(value)
    return _snapshot({
        "schema": "plaino.conversation.submission/1", "binding": asdict(binding),
        "request": request, "origins": list(origins), "provenance": provenance,
    }, max_chars)


def _pending_context_turns(events):
    """Unpublished prepared direct turns remain fenced even after model receipt."""
    pending, markers = set(), set()
    for event in events:
        if event["type"] == "proposal" and event["data"].get("schema") == _CONTEXT_PROPOSAL:
            pending.add(event["turn_id"])
        elif event["type"] == "attempt" and event["data"].get("type") == "context_reconciliation":
            markers.add((event["turn_id"], event["effect_id"]))
        elif event["type"] == "published" or (
            event["type"] == "observation"
            and (event["turn_id"], event["effect_id"]) in markers
            and event["data"].get("schema") == _CONTEXT_RECONCILIATION
            and event["data"].get("complete") is True
        ):
            pending.discard(event["turn_id"])
    return pending


class ResponsesClient(Protocol):
    def create(self, payload: dict) -> dict: ...


class ToolRegistry(Protocol):
    def specifications(self) -> list[dict]: ...
    def dispatch(self, call: dict) -> dict: ...


class TurnStore(Protocol):
    """Each mutation commits before returning; external I/O occurs between calls."""

    def messages(self, session_id: str) -> list[dict]: ...
    def events(self, session_id: str) -> list[dict]: ...
    def begin_turn(self, session_id: str, turn_id: str, request: dict) -> Any: ...
    def record_attempt(self, turn_id: str, effect_id: str, tool_call: dict) -> Any: ...
    def record_observation(self, turn_id: str, effect_id: str, result: dict) -> Any: ...
    def publish_turn(self, turn_id: str, response: dict) -> Any: ...


class MemoryTurnStore:
    """Detached process-local evidence. This store does not survive process loss."""

    def __init__(self):
        self._messages: dict[str, list[dict]] = {}
        self._turns: dict[str, dict] = {}
        self._effects: dict[str, dict] = {}
        self._call_ids: set[str] = set()
        self._events: list[dict] = []
        self._lock = threading.RLock()

    def messages(self, session_id):
        with self._lock:
            return _snapshot(self._messages.get(session_id, []))

    def events(self, session_id):
        with self._lock:
            return _snapshot([event for event in self._events if event["session_id"] == session_id])

    def _event(self, turn_id, kind, data, effect_id=None):
        self._events.append({"session_id": self._turns[turn_id]["session_id"],
                             "turn_id": turn_id, "effect_id": effect_id,
                             "type": kind, "data": data})

    def begin_turn(self, session_id, turn_id, request):
        _identifier("session_id", session_id)
        _identifier("turn_id", turn_id)
        request = _snapshot(request)
        with self._lock:
            if turn_id in self._turns:
                raise ValueError("turn_id already exists")
            self._turns[turn_id] = {"session_id": session_id, "published": False}
            self._event(turn_id, "proposal", request)

    def record_attempt(self, turn_id, effect_id, tool_call):
        _identifier("turn_id", turn_id)
        _identifier("effect_id", effect_id)
        call = _snapshot(tool_call)
        if any(not isinstance(call.get(key), str) or not call[key].strip()
               for key in ("call_id", "name")) or not isinstance(call.get("arguments"), (str, dict)):
            raise ValueError("attempt requires call_id, name and arguments")
        with self._lock:
            if self._turns[turn_id]["published"]:
                raise ValueError("turn is already published")
            if effect_id in self._effects or call["call_id"] in self._call_ids:
                raise ValueError("effect or call ID already exists; reconcile its outcome")
            self._call_ids.add(call["call_id"])
            self._effects[effect_id] = {"turn_id": turn_id, "observed": False}
            self._event(turn_id, "attempt", call, effect_id)

    def record_observation(self, turn_id, effect_id, result):
        _identifier("turn_id", turn_id)
        _identifier("effect_id", effect_id)
        result = _snapshot(result)
        with self._lock:
            effect = self._effects[effect_id]
            if effect["turn_id"] != turn_id or effect["observed"]:
                raise ValueError("effect ownership mismatch or observation already exists")
            effect["observed"] = True
            self._event(turn_id, "observation", result, effect_id)

    def publish_turn(self, turn_id, response):
        _identifier("turn_id", turn_id)
        response = _snapshot(response)
        content = json.dumps(response, separators=(",", ":"), ensure_ascii=True)
        with self._lock:
            turn = self._turns[turn_id]
            if turn["published"] or any(effect["turn_id"] == turn_id and not effect["observed"]
                                        for effect in self._effects.values()):
                raise ValueError("turn is published or has an unobserved effect")
            turn["published"] = True
            self._messages.setdefault(turn["session_id"], []).append(
                {"role": "assistant", "content": content})
            self._event(turn_id, "published", response)


@dataclass(frozen=True, slots=True)
class TurnResult:
    turn_id: str
    response_ids: tuple[str, ...]
    output: tuple[dict, ...]
    messages: tuple[dict, ...]
    telemetry: dict
    responses: tuple[dict, ...]


class TurnError(RuntimeError):
    """Stopped turn; result and pending_observation retain detached local evidence."""

    def __init__(self, message, *, code="boundary_error"):
        super().__init__(message)
        self.code = code
        self.result: TurnResult | None = None
        self.pending_observation: dict | None = None


def _cancellation_probe(cancel):
    """Select one synchronous checkpoint or Event predicate before operational I/O."""
    if cancel is None:
        return None, False
    probe = getattr(cancel, "checkpoint", None)
    checkpoint = callable(probe)
    if not checkpoint:
        probe = getattr(cancel, "is_set", None)
    if not callable(probe):
        raise TypeError("cancel must provide checkpoint() or is_set()") from None

    # Inspect effective invocation, including partials and callable instances,
    # without entering deferred bodies or trusting an instance __call__ shadow.
    target, seen = probe, []
    while not any(target is visited for visited in seen):
        seen.append(target)
        if inspect.ismethod(target):
            target = target.__func__
        elif inspect.isfunction(target) or inspect.isbuiltin(target):
            if (inspect.iscoroutinefunction(target) or inspect.isgeneratorfunction(target)
                    or inspect.isasyncgenfunction(target)):
                raise TypeError("cancellation probes must be synchronous") from None
            break
        else:
            owner = type(target)
            implementation = next((vars(base)["__call__"] for base in owner.__mro__
                                   if "__call__" in vars(base)), None)
            if implementation is None:
                break
            if isinstance(target, partial) and implementation is partial.__call__:
                target = partial.func.__get__(target)
            elif inspect.isbuiltin(implementation) or type(implementation) in (
                types.WrapperDescriptorType, types.MethodDescriptorType,
                types.ClassMethodDescriptorType,
            ):
                break
            else:
                bind = getattr(type(implementation), "__get__", None)
                target = bind(implementation, target, owner) if bind is not None else implementation
    return probe, checkpoint


def _check_cancellation(probe, checkpoint):
    if probe is None:
        return
    value = probe()
    if inspect.isawaitable(value) or inspect.isgenerator(value) or inspect.isasyncgen(value):
        # Closing unstarted native work cannot run its body. Suspended work and
        # custom awaitables remain caller-owned; never drive their finalizers.
        if ((inspect.iscoroutine(value)
             and inspect.getcoroutinestate(value) == inspect.CORO_CREATED)
                or (inspect.isgenerator(value)
                    and inspect.getgeneratorstate(value) == inspect.GEN_CREATED)):
            value.close()
        raise TypeError("cancellation probes must be synchronous") from None
    if not checkpoint and value:
        raise CancellationRequested("cancelled")


_TURN_SCHEMA = "plaino.session.turn/1"


def _reported_usage(response, *, include_usage_details: bool) -> dict[str, int | None]:
    """Copy only provider counters, without coercion or arbitrary metadata."""
    usage = response.get("usage") if isinstance(response, dict) else None
    if usage is None:
        usage = {}
    if type(usage) is not dict:
        raise TurnError("usage must be an object or null", code="invalid_usage")
    details = usage.get("input_tokens_details")
    if details is None:
        details = {}
    if type(details) is not dict:
        raise TurnError("input_tokens_details must be an object or null", code="invalid_usage")
    counters = {"input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "cached_tokens": details.get("cached_tokens")}
    if include_usage_details:
        output_details = usage.get("output_tokens_details")
        if output_details is not None and type(output_details) is not dict:
            raise TurnError("output_tokens_details must be an object or null", code="invalid_usage")
        counters["total_tokens"] = usage.get("total_tokens")
        counters["reasoning_tokens"] = (output_details or {}).get("reasoning_tokens")
    if any(value is not None and (type(value) is not int or value < 0)
           for value in counters.values()):
        raise TurnError("token counts must be nonnegative integers or null", code="invalid_usage")
    return counters


class _ReceiptObject(list):
    """Decoded object members, distinct from arrays and not yet collapsed."""


def _published_messages(content):
    try:
        receipt = json.loads(content, object_pairs_hook=_ReceiptObject)
    except json.JSONDecodeError:
        return None  # Malformed JSON has always been ordinary assistant text.
    except (ValueError, RecursionError):
        # Decoder exhaustion cannot safely establish whether this is a receipt.
        raise ValueError("invalid published conversation receipt") from None
    if not isinstance(receipt, _ReceiptObject) or not any(
        key == "schema" and value == _TURN_SCHEMA for key, value in receipt
    ):
        return None

    # Validate every member, including extensions, before projecting messages.
    # Iteration avoids adding a recursion limit below the decoder's own limit.
    pending = [receipt]
    while pending:
        item = pending.pop()
        if isinstance(item, _ReceiptObject):
            names = set()
            for key, value in item:
                if key in names:
                    raise ValueError("invalid published conversation receipt")
                names.add(key)
                pending.extend((key, value))
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str):
            if any(0xD800 <= ord(character) <= 0xDFFF for character in item):
                raise ValueError("invalid published conversation receipt")
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("invalid published conversation receipt")

    messages = dict(receipt).get("messages")
    if type(messages) is not list:
        raise ValueError("invalid published conversation receipt")
    projected = []
    for item in messages:
        if not isinstance(item, _ReceiptObject):
            raise ValueError("invalid published conversation receipt")
        message = dict(item)
        if message.get("role") not in ("user", "assistant") or not isinstance(message.get("content"), str):
            raise ValueError("invalid published conversation receipt")
        projected.append({"role": message["role"], "content": message["content"]})
    return projected


def prepare_conversation_history(rows):
    """Admit published receipts and return detached user/assistant text history.

    Only assistant root objects claiming plaino.session.turn/1 are expanded.
    Other content keeps its original spelling. No prefix is returned if any
    claimed receipt fails admission; store and iterator failures propagate.
    """
    messages = []
    for row in rows:
        role, content = row["role"], row["content"]
        published = _published_messages(content) if role == "assistant" and isinstance(content, str) else None
        if published is not None:
            messages.extend(published)
        else:
            if role not in ("user", "assistant") or not isinstance(content, str):
                raise ValueError("invalid published conversation message")
            messages.append({"role": role, "content": content})
    return messages


def _validate_messages(output):
    """Validate the whole response before admitting any of its consequences."""
    for item in output:
        if item.get("type") != "message":
            continue
        if item.get("role") != "assistant":
            raise TurnError("message requires assistant role", code="invalid_response")
        if item.get("status", "completed") != "completed":
            raise TurnError("assistant message must be completed", code="invalid_response")
        content = item.get("content")
        if not isinstance(content, list) or any(type(part) is not dict for part in content):
            raise TurnError("assistant message requires a list of content objects",
                            code="invalid_response")
        for part in content:
            if part.get("type") == "output_text" and not isinstance(part.get("text"), str):
                raise TurnError("output_text requires string text", code="invalid_response")
            if part.get("type") == "refusal" and not isinstance(part.get("refusal"), str):
                raise TurnError("refusal requires a string refusal", code="invalid_response")


def _preflight_calls(calls, dispatched_ids):
    """Check all envelopes and turn-local correlations without consuming IDs."""
    batch_ids = set()
    for call in calls:
        if (any(not isinstance(call.get(key), str) or not call[key].strip()
                for key in ("call_id", "name"))
                or not isinstance(call.get("arguments"), str)
                or call.get("status", "completed") != "completed"):
            raise TurnError("function_call requires explicit call_id, name and JSON arguments",
                            code="invalid_call")
        if call["call_id"] in dispatched_ids or call["call_id"] in batch_ids:
            raise TurnError("duplicate call_id; reconcile original outcome", code="duplicate_call")
        batch_ids.add(call["call_id"])


class TurnRunner:
    """One continuation owner. Inject client/registry/store public atomic APIs."""

    def __init__(self, client: ResponsesClient, tools: ToolRegistry | None = None,
                 store: TurnStore | None = None, *,
                 tool_observations: ToolObservations | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 include_usage_details: bool = False):
        if type(include_usage_details) is not bool:
            raise TypeError("include_usage_details must be a bool")
        if not callable(getattr(client, "create", None)):
            raise TypeError("client must provide create(payload)")
        if tools is not None and any(not callable(getattr(tools, name, None))
                                     for name in ("specifications", "dispatch")):
            raise TypeError("tools must provide specifications() and dispatch(call)")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.client = client
        self.tools = tools
        self.store = store if store is not None else MemoryTurnStore()
        self.tool_observations = tool_observations
        self.clock = clock
        self._include_usage_details = include_usage_details

    def reconcile(self, session_id: str, turn_id: str, evidence: dict) -> None:
        """Record caller-established facts for an unpublished prepared turn.

        Never replay a request/effect or publish a retained answer. The marker
        stays unknown until all earlier unknown attempts have observations.
        """
        if type(evidence) is not dict or not evidence:
            raise ValueError("reconciliation requires a nonempty evidence object")
        observation = _snapshot({"schema": _CONTEXT_RECONCILIATION,
                                 "evidence": evidence}, 1_000_000)
        events = self.store.events(session_id)
        if turn_id not in _pending_context_turns(events):
            raise ValueError("no unpublished prepared turn in this session")
        unknown = set()
        for event in events:
            if event["turn_id"] == turn_id:
                if event["type"] == "attempt":
                    unknown.add(event["effect_id"])
                elif event["type"] == "observation":
                    unknown.discard(event["effect_id"])
        marker = uuid.uuid4().hex
        self.store.record_attempt(turn_id, marker, {
            "type": "context_reconciliation", "name": "session.reconcile",
            "call_id": f"{turn_id}:reconcile:{marker}", "arguments": {},
        })
        for effect_id in sorted(unknown):
            self.store.record_observation(turn_id, effect_id, _snapshot(observation))
        self.store.record_observation(turn_id, marker, {**observation, "complete": True})

    def run(self, session_id: str, user_input: str, *, model: str = "gpt-4.1",
            instructions: str | None = None,
            prepared_context: PreparedConversationContext | None = None,
            authority: Authority | None = None, max_context_chars: int = 1_000_000,
            max_tool_rounds: int = 8, cancel: object | None = None,
            assistant_history: Literal["all_responses", "final_response"] = "all_responses") -> TurnResult:
        """Select assistant text for publication without filtering response evidence."""
        if type(assistant_history) is not str or assistant_history not in ("all_responses", "final_response"):
            raise ValueError("assistant_history must be 'all_responses' or 'final_response'")
        cancel_probe, cancel_checkpoint = _cancellation_probe(cancel)
        if instructions is not None:
            if not isinstance(instructions, str):
                raise TypeError("instructions must be a string or None") from None
            # Capture string contents, bypassing subclass display/iteration hooks.
            instructions = str.__str__(instructions)
            _scalar_string(instructions)
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a nonempty string")
        if not isinstance(user_input, str):
            raise TypeError("user_input must be a string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a nonempty string")
        for text in (session_id, model, user_input):
            _scalar_string(text)
        if type(max_tool_rounds) is not int or max_tool_rounds < 0:
            raise ValueError("max_tool_rounds must be a nonnegative integer")
        context = _prepare_submission(prepared_context, authority, session_id, user_input,
                                      model, instructions, max_context_chars)
        if context is not None:
            instructions = context["request"]["instructions"]

        turn_id = uuid.uuid4().hex
        responses, output, ids, messages = [], [], [], []
        telemetry = {"model": model, "tool_calls": 0, "response_count": 0, "status": "running",
                     "response_ids": [], "time_to_first_response_seconds": None,
                     "total_latency_seconds": None, "timing_error": None,
                     "usage": _reported_usage(None, include_usage_details=self._include_usage_details)}
        pending = None
        started = last_time = None
        failure_status = "unknown"

        def elapsed():
            nonlocal started, last_time
            if telemetry["timing_error"] is not None:
                return None
            try:
                value = self.clock()
                if type(value) not in (int, float):
                    raise ValueError("invalid clock")
                if (not math.isfinite(float(value))
                        or (last_time is not None and value < last_time)):
                    raise ValueError("invalid clock")
                # Preserve represented differences before converting to seconds.
                # Mixed arithmetic would round the integer operand to a float.
                difference = (0 if started is None else
                              value - started if type(value) is type(started) else
                              Fraction(value) - Fraction(started))
                duration = float(difference)
                if not math.isfinite(duration):
                    raise ValueError("invalid clock")
            except Exception:
                # Instrumentation must not discard a returned provider receipt or
                # mask a failed effect boundary with a second clock exception.
                telemetry["timing_error"] = "invalid_clock"
                return None
            if started is None:
                started = value
            last_time = value
            return duration

        def check_clock():
            if telemetry["timing_error"] is not None:
                raise TurnError("clock must return finite nondecreasing seconds", code="invalid_clock")

        def result():
            return TurnResult(turn_id, tuple(ids), tuple(_snapshot(output)),
                              tuple(_snapshot(messages)), _snapshot(telemetry),
                              tuple(_snapshot(responses)))

        def check_cancel():
            _check_cancellation(cancel_probe, cancel_checkpoint)

        def observe_response(effect_id, raw):
            nonlocal pending
            received_at = elapsed()
            response = _snapshot(raw)
            responses.append(response)
            if isinstance(response, dict):
                if isinstance(response.get("id"), str) and response["id"].strip():
                    ids.append(response["id"])
                if isinstance(response.get("output"), list):
                    output.extend(response["output"])
            telemetry["response_count"] = len(responses)
            if len(responses) == 1:
                telemetry["time_to_first_response_seconds"] = received_at
            pending = {"effect_id": effect_id, "result": {"type": "model_response", "response": response}}
            self.store.record_observation(turn_id, effect_id, _snapshot(pending["result"]))
            pending = None
            # Validate usage after preserving original evidence. Unknowns stay
            # unknown in sums.
            usage = _reported_usage(response, include_usage_details=self._include_usage_details)
            telemetry["usage"] = {
                key: value if len(responses) == 1 else
                None if value is None or telemetry["usage"][key] is None else
                telemetry["usage"][key] + value
                for key, value in usage.items()
            }
            return response

        try:
            check_cancel()
            elapsed()
            check_clock()
            # The event log is the store's public durable boundary. An unresolved
            # attempt fences a new run even if the provider changes its call ID.
            unresolved = set()
            retained_events = list(self.store.events(session_id))
            for event in retained_events:
                if event["type"] == "attempt":
                    unresolved.add(event["effect_id"])
                elif event["type"] == "observation":
                    unresolved.discard(event["effect_id"])
            if unresolved or _pending_context_turns(retained_events):
                raise TurnError("earlier attempts require caller-owned reconciliation",
                                code="needs_reconciliation")
            definitions = _snapshot(self.tools.specifications()) if self.tools is not None else []
            if not isinstance(definitions, list) or any(type(item) is not dict for item in definitions):
                raise ValueError("specifications must return an array of definitions")
            if context is None:
                history = prepare_conversation_history(self.store.messages(session_id))
                request = {"model": model, "input": [*history, {"role": "user", "content": user_input}]}
            else:
                request = _snapshot(context["request"])
            if instructions is not None:
                request["instructions"] = instructions
            if definitions:
                request["tools"] = definitions
            proposal = request if context is None else {
                "schema": _CONTEXT_PROPOSAL, "request": request, "context": context,
            }
            if context is not None:
                proposal = _snapshot(proposal, max_context_chars)
            self.store.begin_turn(session_id, turn_id, _snapshot(proposal))
            rounds = 0
            dispatched_call_ids = set()
            seen_response_ids = set()
            while True:
                check_cancel()
                effect_id = uuid.uuid4().hex
                self.store.record_attempt(turn_id, effect_id, {
                    "type": "model_request", "call_id": f"{turn_id}:model:{len(responses)}",
                    "name": "responses.create", "arguments": _snapshot(request),
                })
                check_cancel()
                # A thrown request leaves an unobserved attempt, never an automatic retry.
                try:
                    raw = self.client.create(_snapshot(request))
                except Exception as error:
                    # The public client retains provider-declared failures here.
                    if isinstance(getattr(error, "response", None), dict):
                        observe_response(effect_id, error.response)
                        # Classify the provider outcome only after its response
                        # observation is durable. A failed observation is a local
                        # boundary failure and therefore remains ambiguous.
                        # Keep the request exception primary if timing also fails.
                        failure_status = ("cancelled" if error.response.get("status") == "cancelled"
                                          else "provider_error")
                    raise
                response = observe_response(effect_id, raw)
                # Retain normally returned evidence before rejecting timing, but
                # stop before any tool, continuation or publication.
                check_clock()
                if (not isinstance(response, dict) or not isinstance(response.get("id"), str)
                        or not response["id"].strip() or not isinstance(response.get("output"), list)
                        or any(type(item) is not dict for item in response["output"])):
                    raise TurnError("invalid Responses envelope", code="invalid_response")
                if response.get("status") != "completed" or response.get("error") is not None:
                    failure_status = ("provider_error" if response.get("error") is not None
                                      or response.get("status") == "failed" else
                                      "cancelled" if response.get("status") == "cancelled" else
                                      "incomplete" if response.get("status") in
                                      ("incomplete", "queued", "in_progress") else "invalid_response")
                    raise TurnError("provider response is not completed; inspect retained evidence",
                                    code="unfinished_response")
                if response.get("incomplete_details") is not None:
                    raise TurnError("completed response declares incomplete details", code="invalid_response")
                if response["id"] in seen_response_ids:
                    raise TurnError("response ID reused within the turn", code="invalid_response")
                seen_response_ids.add(response["id"])
                if any(item.get("type") == "custom_tool_call" for item in response["output"]):
                    raise TurnError("custom tool proposals are not supported", code="unsupported_tool")
                _validate_messages(response["output"])
                check_cancel()
                calls = [item for item in response["output"] if item.get("type") == "function_call"]
                if not calls:
                    break
                if rounds >= max_tool_rounds:
                    raise TurnError("max_tool_rounds exceeded; no further tools dispatched", code="tool_limit")
                _preflight_calls(calls, dispatched_call_ids)
                rounds += 1
                continuation = []
                for call in calls:
                    if self.tools is None:
                        raise TurnError("function_call requires an explicit registry", code="missing_tools")
                    if self.tool_observations is None:
                        raise TurnError("wire ToolRegistry(observe=...) to tool_observations before dispatch",
                                        code="missing_tool_observations")
                    check_cancel()
                    dispatched_call_ids.add(call["call_id"])
                    effect_id = uuid.uuid4().hex
                    self.store.record_attempt(turn_id, effect_id, _snapshot(call))
                    check_cancel()
                    telemetry["tool_calls"] += 1
                    cursor = len(self.tool_observations.events()) if self.tool_observations else 0
                    observation = _snapshot(self.tools.dispatch(_snapshot(call)))
                    pending = {"effect_id": effect_id, "result": observation}
                    if (not isinstance(observation, dict) or observation.get("type") != "function_call_output"
                            or observation.get("call_id") != call["call_id"]
                            or not isinstance(observation.get("output"), str)):
                        raise TurnError("dispatch must return a correlated function_call_output",
                                        code="invalid_tool_output")
                    terminal = [] if self.tool_observations is None else [
                        event for event in self.tool_observations.events()[cursor:]
                        if event.get("phase") in ("completed", "failed")
                    ]
                    if len(terminal) != 1:
                        raise TurnError("dispatch requires a correlated terminal observation",
                                        code="needs_reconciliation")
                    dispatch = terminal[0]
                    observed_call = dispatch.get("call")
                    correlated = (
                        isinstance(observed_call, dict)
                        and all(observed_call.get(key) == call[key]
                                for key in ("call_id", "name", "arguments"))
                        and dispatch.get("result") == observation
                        and type(dispatch.get("handler_started")) is bool
                        and (dispatch["phase"] != "completed" or dispatch["handler_started"])
                    )
                    if not correlated or (dispatch["phase"] == "failed" and dispatch["handler_started"]):
                        # Keep the terminal fact without settling the original
                        # effect. Both stores recover its unobserved attempt.
                        pending = {"effect_id": effect_id, "result": observation,
                                   "dispatch": dispatch, "needs_reconciliation": True}
                        evidence_id = uuid.uuid4().hex
                        self.store.record_attempt(turn_id, evidence_id, {
                            "type": "dispatch_observation", "call_id": f"{turn_id}:dispatch:{effect_id}",
                            "name": "tools.dispatch.observation", "arguments": {
                                "effect_id": effect_id, "observation": dispatch},
                        })
                        self.store.record_observation(turn_id, evidence_id, _snapshot(dispatch))
                        raise TurnError("dispatch outcome requires caller-owned reconciliation",
                                        code="needs_reconciliation")
                    self.store.record_observation(turn_id, effect_id, _snapshot(observation))
                    pending = None
                    continuation.append(observation)
                request = {"model": model, "previous_response_id": response["id"], "input": continuation}
                if instructions is not None:
                    request["instructions"] = instructions
                if definitions:
                    request["tools"] = definitions

            # Provider output stays original evidence; the conversation gets a text view.
            messages.append({"role": "user", "content": user_input})
            history_output = response["output"] if assistant_history == "final_response" else output
            for item in history_output:
                if item.get("type") == "message":
                    parts = [part["text"] if part.get("type") == "output_text" else part["refusal"]
                             for part in item["content"] if part.get("type") in ("output_text", "refusal")]
                    if parts:
                        messages.append({"role": "assistant", "content": "".join(parts)})
            check_cancel()
            telemetry["total_latency_seconds"] = elapsed()
            check_clock()
            check_cancel()
            telemetry["status"] = "completed"
            telemetry["response_ids"] = list(ids)
            publication = {"schema": _TURN_SCHEMA, "messages": messages, "responses": responses,
                           "output": output, "telemetry": telemetry}
            pending = {"publication": _snapshot(publication)}
            self.store.publish_turn(turn_id, _snapshot(publication))
            # The durable receipt measures up to publication submission. The
            # returned measurement additionally includes its acknowledgement.
            telemetry["total_latency_seconds"] = elapsed()
            return result()
        except BaseException as error:
            messages.clear()
            telemetry["total_latency_seconds"] = elapsed() if started is not None else None
            if isinstance(error, CancellationRequested):
                failure_status = "cancelled"
            elif isinstance(error, TurnError):
                failure_status = (error.code if error.code in
                                  ("cancelled", "invalid_response", "invalid_usage", "invalid_clock",
                                   "needs_reconciliation") else
                                  failure_status if error.code == "unfinished_response" else "failed")
            telemetry["status"] = failure_status
            telemetry["response_ids"] = list(ids)
            if not isinstance(error, Exception):
                # Preserve interrupts as interrupts; durable attempts remain available.
                raise
            if isinstance(error, CancellationRequested):
                failure = TurnError("turn cancelled; reconcile any prior attempts", code="cancelled")
            elif isinstance(error, TurnError):
                failure = error
            else:
                failure = TurnError("turn boundary failed; inspect retained attempts before resubmitting")
            failure.result = result()
            failure.pending_observation = _snapshot(pending)
            if failure is error:
                raise
            if isinstance(error, CancellationRequested):
                raise failure from None
            raise failure from error
