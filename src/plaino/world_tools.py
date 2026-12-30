"""Explicit provider selection, exact-call grants and turn-owned dispatch evidence."""

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from functools import partial
import hashlib
import inspect
import json
import time
from typing import Literal

from plaino.cancellation import CancellationToken
from plaino.context import Passage, Source
from plaino.context_request import _evidence_envelope
from plaino.conversation_context import ConversationBinding
from plaino.event_output import EventOutputLimits, ResponsesEventAdapter
from plaino.grant_store import ConsumptionReceipt, GrantConflict, GrantStore
from plaino.recovery import PendingDispatch, _dispatch_terminal, inspect_pending_dispatch
from plaino.session import ToolObservations, TurnError, TurnStore, _preflight_calls
from plaino.streaming_store import _name
from plaino.streaming_turn import NumberedStreamingTurnLimits, StreamingTurnLimits
from plaino.telemetry import TurnTelemetry
from plaino.tool_permissions import PermissionGrant, PermissionProposal, authorize
from plaino.tools import ObservationError, ToolRegistry, _arguments, _json_value, _pairs, _signature_target


def _capture(value):
    # Charge every serialized occurrence before copying can expand shared input.
    # Use the registry's finite depth/node limits and active-path cycle check.
    _json_value(value)
    return json.loads(json.dumps(value, allow_nan=False))


class WorldPreconditionError(ValueError):
    """Preflight or native execution refused before any consequence.

    Providers must never use this error after an effect may have started. The
    code is trusted static text; other execution failures remain ambiguous.
    """

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class WorldDispatchError(RuntimeError):
    """Missing durable ownership or unresolved evidence prevents dispatch."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class WorldTool:
    """A trusted selected handler and its side-effect-free current preflight.

    binding identifies provider/configuration revision, including the allowed
    root and command policy. Change it whenever that configuration changes.
    execute must itself enforce preconditions at the consequence boundary;
    preflight cannot make a filesystem check and a later write atomic.
    """

    name: str
    description: str
    parameters: dict
    effect: str
    binding: str
    preflight: Callable
    execute: Callable
    settled: Callable[[dict, dict], bool] | None = None


@dataclass(frozen=True)
class GrantSelection:
    """Host-selected grant revision, never taken from model arguments."""

    grant_id: str
    revision: int


@dataclass(frozen=True, slots=True, kw_only=True)
class WorldAdmission(PendingDispatch):
    """Local writes for one unresolved function, not evidence of execution."""
    receipt: ConsumptionReceipt
    admission_effect_id: str | None = None
    state: Literal["receipt_only", "admission_pending", "admission_observed"] = "receipt_only"

_encoded = partial(json.dumps, sort_keys=True, allow_nan=False, separators=(",", ":"))

def _permission(session_id, name, binding, parameters, effect, arguments):
    if type(arguments) is not dict:
        raise ValueError("arguments must be an object")
    scope = _capture({"schema": "plaino.world.scope/1", "name": name,
                      "binding": binding, "parameters": parameters,
                      "effect": effect, "arguments": arguments})
    digest = hashlib.sha256(_encoded(scope).encode("ascii")).hexdigest()
    return PermissionProposal(session_id, f"{name}@sha256:{digest}", effect)

def _admission_call(name, binding, arguments, receipt, claimed_at, publication):
    grant = receipt.grant
    if (type(claimed_at) not in (int, float) or not grant.granted_at <= claimed_at < grant.expires_at
            or float(claimed_at) != receipt.claimed_at or grant.one_use and claimed_at != grant.consumed_at):
        raise ValueError("inconsistent claim time")
    evidence = dict(schema="plaino.world.admission/1", effect_id=receipt.attempt_id, attempt_id=receipt.attempt_id,
                    call_id=receipt.call_id, tool=name, binding=binding, arguments=arguments,
                    permission=asdict(grant.proposal), claim=asdict(replace(receipt, claimed_at=claimed_at)))
    if publication is not None: evidence["active_publication"] = publication
    return dict(type="world_admission", name="world.admission", call_id=receipt.attempt_id+":world-admission", arguments=evidence)

def _linked_admission(effect, pending, admission_id):
    call, result = effect["tool_call"], effect["result"] or {}
    copies = (call.get("arguments"), result.get("evidence"))
    if (call.get("type") != "world_admission" and call.get("name") != "world.admission"
            and result.get("type") != "world_admission" and not any(
                isinstance(copy, dict) and copy.get("schema") == "plaino.world.admission/1" for copy in copies)):
        return effect["effect_id"] == admission_id
    return admission_id in (effect["effect_id"], effect["call_id"]) or any(
        pending.effect_id in (link.get("effect_id"), link.get("attempt_id")) or link.get("call_id") == pending.call_id
        for copy in copies if isinstance(copy, dict) for link in (copy, copy.get("claim")) if isinstance(link, dict))

def _completed_response(model, proposal, pending):
    variant = NumberedStreamingTurnLimits if "first_sequence" in proposal["limits"] else StreamingTurnLimits
    observation, bounds = model["result"], variant(**proposal["limits"])
    limits = EventOutputLimits(bounds.max_events, bounds.max_event_chars, bounds.max_raw_evidence_chars,
                               bounds.max_depth, bounds.max_nodes)
    adapter = ResponsesEventAdapter(observation["response_id"], origin=model["effect_id"], turn=pending.turn_id, limits=limits)
    telemetry = TurnTelemetry(clock=lambda: 0, include_usage_details=proposal.get("include_usage_details", False))
    events = observation["raw_evidence"]
    if proposal["limits"] != asdict(bounds) or not events or events[-1]["type"] != "response.completed":
        raise ValueError("invalid stream limits or terminal")
    emitted, chars = [], 0
    for index, event in enumerate(events):
        if isinstance(bounds, NumberedStreamingTurnLimits) and (
                type(event.get("sequence_number")) is not int or event["sequence_number"] != bounds.first_sequence + index):
            raise ValueError("invalid stream sequence")
        if adapter.response_status != "in_progress":
            raise ValueError("events after terminal")
        outputs = adapter.feed(event)
        telemetry.record(event)
        emitted.extend(outputs)
        chars += sum(len(item.event.text or "") for item in outputs)
        if len(emitted) > bounds.max_output_events or chars > bounds.max_output_chars:
            raise ValueError("stream exceeds output budget")
    response, measured = events[-1]["response"], telemetry.snapshot()
    if (any(_encoded(observation["telemetry"][key]) != _encoded(measured[key])
            for key in ("status", "usage", "event_count", "event_counts"))
            or observation["schema"] != "plaino.streaming.observation/1" or observation["status"] != "completed"
            or observation["terminal_status"] != "completed" or adapter.response_status != "completed"
            or response["id"] != observation["response_id"] or response.get("error") is not None
            or observation.get("error") is not None or observation.get("cleanup_error") is not None):
        raise ValueError("invalid stream completion")
    return response, emitted

def _occurrences(records, batch, expected):
    calls, items = {call["call_id"] for call in batch}, {call["id"] for call in batch}
    positions = [record for record in expected if record["call_id"] in calls or record["item_id"] in items]
    linked = []
    for record in records:
        raw = record["event"]["raw"]
        if raw is not None:
            event = json.loads(raw, object_pairs_hook=_pairs)
            if event["type"] == "response.completed":
                response = event["response"]
                if event.get("response_id") not in (None, response["id"]) or response.get("error") is not None:
                    raise ValueError("inconsistent retained response")
                event = (event["type"], response["id"], response["status"], [
                    (index, item) for index, item in enumerate(response["output"])
                    if item.get("call_id") in calls or item.get("id") in items])
            record = dict(record, event=dict(record["event"], raw=event))
        if (raw is not None or record["call_id"] in calls or record["item_id"] in items or any(
                record["event"]["reference"] == position["event"]["reference"] or
                _encoded([record["response_id"], record["output_index"]]) ==
                _encoded([position["response_id"], position["output_index"]]) for position in positions)):
            linked.append(record)
    return _encoded(linked)

def _stream_output(evidence, call, *, pending=False):
    terminal, output = _dispatch_terminal(evidence, call)
    if (set(evidence) != {"result", "dispatch"} and not (pending and "registry_observation" in terminal)
            or set(terminal["call"]) != {"call_id", "name", "arguments"}
            or not pending and terminal["phase"] == "failed" and terminal["handler_started"]):
        raise ValueError("unresolved prior dispatch")
    return output

def _initial_request(proposal, tool, session_id):
    request, messages = proposal["request"], proposal["request"]["input"]
    _name(request["model"], "model")
    if (request.keys() - {"model", "input", "instructions", "stream", "tools"} or request["stream"] is not True
            or type(request.get("instructions", "")) is not str or type(messages) is not list or messages[-1]["role"] != "user"):
        raise ValueError("invalid initial request")
    if "context" in proposal:
        context = proposal["context"]
        binding = ConversationBinding(**context["binding"])
        origins, provenance = context["origins"], context["provenance"]
        instructions = origins.count("governing")
        if (context["schema"] != "plaino.conversation.submission/1" or binding.session_scope != session_id
                or not 0 < len(origins) == len(provenance) <= 4096 or origins[-1] != "current_input"
                or origins.count("current_input") != 1 or len(messages) != len(origins) - instructions
                or _encoded(context["request"]) != _encoded({key: request[key] for key in ("model", "input", "instructions")})):
            raise ValueError("invalid prepared request")
        groups, group = ("governing", "selected", "required_effect", "recent", "current_input"), 0
        messages_seen, governing = [], []
        for index, (origin, entry) in enumerate(zip(origins, provenance, strict=True)):
            group = groups.index(origin, group)
            source = Source(**entry["source"])
            slot = index - instructions
            path = ["instructions"] if not group else ["input", slot, "content", 0, "text"]
            if (_encoded([entry["item_index"], entry["request_path"]]) != _encoded([index, path])
                    or entry["kind"] != ("instruction", "evidence", "evidence", "message", "message")[group]
                    or not group and source.scope != binding.project_scope
                    or group == 2 and source.scope not in (binding.project_scope, session_id)):
                raise ValueError("misaligned provenance")
            start, end = entry["request_start"], entry["request_end"]
            text = request["instructions"][start:end] if not group else messages[slot]["content"][0]["text"]
            expected_start = sum(len(part) + 2 for part in governing) if not group else 0
            if (type(start) is not int or type(end) is not int or not group and not text.strip()
                    or [start, end] != [expected_start, expected_start + len(text)]):
                raise ValueError("invalid origin range")
            passage = Passage(source, entry["start"], entry["end"],
                              json.loads(text, object_pairs_hook=_pairs)["text"] if group in (1, 2) else text)
            if not group:
                governing.append(text)
            elif group in (1, 2):
                if messages[slot]["role"] != "user" or text != _evidence_envelope(source, passage):
                    raise ValueError("invalid evidence origin")
            else:
                messages_seen.append(passage)
                if source.scope != session_id or source.role != messages[slot]["role"]:
                    raise ValueError("invalid input origin")
        if messages_seen[-1] in messages_seen[:-1]:
            raise ValueError("duplicate current input")
        if request["instructions"] != "\n\n".join(governing):
            raise ValueError("unattributed prepared instructions")
    for message in messages:
        content = message["content"]
        text = content[0]["text"] if "context" in proposal else content
        if (set(message) != {"role", "content"} or message["role"] not in ("user", "assistant") or type(text) is not str
                or "context" in proposal and content != [{"type": "input_text", "text": text}]):
            raise ValueError("invalid message")
    advertised, = [spec for spec in request["tools"] if spec.get("name") == tool.name]
    description = advertised["description"]
    if type(description) is not str or not description.strip():
        raise ValueError("invalid historical tool description")
    _json_value(description)
    expected = dict(type="function", name=tool.name, description=description, parameters=tool.parameters, strict=False)
    if _encoded(advertised) != _encoded(expected):
        raise ValueError("incompatible tool advertisement")
    return request

def _prior_admission(entry, owner, publication, session_id, request):
    call, evidence = owner["tool_call"], entry["tool_call"]["arguments"]
    terminal, _ = _dispatch_terminal(owner["result"], call)
    if terminal["handler_started"] is not True:
        raise ValueError("prior admission without handler entry")
    claim = evidence["claim"]
    grant = dict(claim["grant"])
    grant["proposal"] = PermissionProposal(**grant["proposal"])
    receipt = ConsumptionReceipt(**dict(claim, grant=PermissionGrant(**grant)))
    if type(evidence["binding"]) is not str or not evidence["binding"].strip():
        raise ValueError("invalid prior binding")
    definition, = [spec for spec in request["tools"] if spec.get("name") == call["name"]]
    if definition["type"] != "function" or definition["strict"] is not False:
        raise ValueError("invalid prior tool advertisement")
    arguments = json.loads(call["arguments"], object_pairs_hook=_pairs)
    _arguments(arguments, definition["parameters"])
    permission = _permission(session_id, call["name"], evidence["binding"], definition["parameters"],
                             receipt.grant.proposal.effect, arguments)
    expected = _admission_call(call["name"], evidence["binding"], arguments,
        replace(receipt, claimed_at=float(receipt.claimed_at)), receipt.claimed_at, publication)
    if (entry["effect_id"] != owner["effect_id"] + ":world-admission"
            or receipt.attempt_id != owner["effect_id"] or receipt.call_id != call["call_id"]
            or type(receipt.revision) is not int or receipt.revision < 2
            or receipt.grant.proposal != permission or receipt.grant.revoked_at is not None
            or _encoded(entry["tool_call"]) != _encoded(expected)
            or _encoded(entry["result"]) != _encoded(dict(type="world_admission", evidence=expected["arguments"]))):
        raise ValueError("invalid prior admission")

def _verify_rounds(proposal, pending, effects, position, tool, publication):
    request = _initial_request(proposal, tool, pending.session_id)
    limit, seen = proposal["max_tool_rounds"], set()
    models = [index for index, entry in enumerate(effects[:position]) if entry["tool_call"].get("type") == "model_request"]
    if type(limit) is not int or not 1 <= len(models) <= limit:
        raise ValueError("ineligible model rounds")
    for number, index in enumerate(models):
        model, final = effects[index], index == models[-1]
        expected = dict(type="model_request", name="responses.stream", call_id=f"{pending.turn_id}:model:{number}", arguments=request)
        if _encoded(model["tool_call"]) != _encoded(expected):
            raise ValueError("inconsistent stream request")
        response, outputs = _completed_response(model, proposal, pending)
        output = response["output"]
        batch = [item for item in output if item.get("type") == "function_call"]
        _preflight_calls(batch, seen)
        if (not batch or any(call.get("status") != "completed" for call in batch)
                or any(item.get("type") == "custom_tool_call" or item.get("type") == "message" and
                       (item.get("role") != "assistant" or item.get("status") != "completed") for item in output)):
            raise ValueError("ineligible stream batch")
        owners = [item for item in output if item.get("call_id") == pending.call_id]
        if _encoded(owners) != _encoded([pending.tool_call] if final else []):
            raise ValueError("ambiguous stream call")
        stop = position + 1 if final else models[number + 1]
        calls = []
        for entry in effects[index+1:stop]:
            if entry is effects[1]:
                continue
            if entry["tool_call"].get("type") == "world_admission" and calls:
                _prior_admission(entry, calls[-1], publication, pending.session_id, request)
            else:
                calls.append(entry)
        if final:
            batch = batch[:batch.index(pending.tool_call) + 1]
        emitted = [asdict(item) for item in outputs]
        if (_encoded([entry["tool_call"] for entry in calls]) != _encoded(batch)
                or _occurrences(model["result"]["output_events"], batch, emitted) != _occurrences(emitted, batch, emitted)):
            raise ValueError("inconsistent dispatch order")
        seen.update(call["call_id"] for call in batch)
        request = {**request, "previous_response_id": response["id"],
                   "input": [_stream_output(entry["result"], entry["tool_call"]) for entry in calls if entry["result"] is not None]}

def _publication_link(row, pending, position, tool, admission):
    effects, proposal, turn_id = row["effects"], row["request"], pending.turn_id
    markers = [effect for effect in effects if effect["tool_call"].get("type") == "stream_publication"]
    if not markers and proposal.get("schema") != "plaino.streaming.proposal/1":
        return None
    marker, = markers
    link = dict(turn_id=turn_id, effect_id=marker["effect_id"], model_effect_id=effects[0]["effect_id"])
    if (proposal.get("schema") != "plaino.streaming.proposal/1" or position < 2 or marker is not effects[1]
            or any(entry["result"] is None and entry is not marker for entry in effects[:position])
            or effects[0]["tool_call"].get("type") != "model_request"
            or marker["tool_call"] != dict(type="stream_publication", name="stream.publish", call_id=f"{turn_id}:publication",
                                           arguments={"model_effect_id": link["model_effect_id"]})):
        raise ValueError("invalid publication link")
    result, tail = marker["result"], effects[position + 1:]
    if admission is not None and tail.pop(0) is not admission:
        raise ValueError("misplaced admission")
    if pending.diagnostic_effect_id is not None:
        if tail.pop(0)["effect_id"] != pending.diagnostic_effect_id:
            raise ValueError("misplaced diagnostic")
        if pending.diagnostic is not None:
            _stream_output(pending.diagnostic, pending.tool_call, pending=True)
    for entry in tail:
        if entry["result"] is not None or entry["tool_call"] != {
                "type": "stream_reconciliation", "name": "stream.reconcile", "arguments": {},
                "call_id": f"{turn_id}:reconcile:{entry['effect_id']}"}:
            raise ValueError("invalid reconciliation suffix")
    if result is not None and (set(result) != {"schema", "evidence"} or result["schema"] != "plaino.streaming.reconciliation/1"
            or not isinstance(result.get("evidence"), dict) or not result["evidence"] or not tail):
        raise ValueError("invalid interrupted reconciliation")
    _verify_rounds(proposal, pending, effects, position, tool, link)
    return link


def _refusal(code):
    return {"error": {"code": code, "message": "World tool refused before provider execution."}}


def _close_catalogue_reader(reader):
    close = getattr(reader, "close", None)
    if close is None:
        return
    returned = close()
    if (inspect.isawaitable(returned) or inspect.isgenerator(returned)
            or inspect.isasyncgen(returned)):
        # Only an unstarted native coroutine can be disposed without running
        # producer code. Suspended and other deferred work stays producer-owned.
        if (inspect.iscoroutine(returned)
                and inspect.getcoroutinestate(returned) == inspect.CORO_CREATED):
            returned.close()
        raise TypeError("catalogue reader close must complete synchronously")


class WorldTools:
    """ToolRegistry-compatible adapter for one serialized session/turn owner.

    No turn loop, grant database, replay or provider fallback is introduced.
    The owner records the original attempt before calling dispatch. Auxiliary
    admission evidence goes to that same owner's store before provider I/O.
    """

    def __init__(self, *, session_id: str, store: TurnStore, grants: GrantStore,
                 tools: Iterable[WorldTool], select_grant: Callable[[dict], GrantSelection | None],
                 observations: ToolObservations, clock: Callable[[], float] = time.time,
                 cancellation: CancellationToken | None = None):
        if cancellation is not None and not isinstance(cancellation, CancellationToken):
            raise TypeError("cancellation must be a CancellationToken or None")
        PermissionProposal(session_id, "world", "read")
        _capture(session_id)
        if not callable(select_grant) or not callable(clock):
            raise TypeError("select_grant and clock must be callable")
        self.session_id = session_id
        self.store = store
        self.grants = grants
        self.observations = observations
        self._select_grant = select_grant
        self._clock = clock
        self._cancellation = cancellation
        self._tools = {}
        self._context = None
        self._settlement = self._failed_terminal = None
        self._stream_owner = None
        definitions = []
        validation = ToolRegistry()
        reader = iter(tools)
        try:
            while True:
                try:
                    tool = next(reader)
                except StopIteration:
                    break
                if (tool.effect not in ("read", "write", "external")
                        or type(tool.binding) is not str or not tool.binding.strip()
                        or not callable(tool.preflight) or not callable(tool.execute)):
                    raise ValueError("select an explicit binding, effect, preflight and handler")
                if tool.name in self._tools:
                    raise ValueError("select only one binding per tool name")
                if tool.settled is not None and not callable(tool.settled):
                    raise TypeError("settled must be callable or None")
                captured = WorldTool(tool.name, tool.description, _capture(tool.parameters),
                                     tool.effect, tool.binding, tool.preflight, tool.execute, tool.settled)
                # Preserve the registry's synchronous-handler admission even though
                # the installed handler is an authorization wrapper.
                validation.register(tool.name, tool.description, captured.parameters, tool.execute)
                ToolRegistry().register(tool.name, tool.description, captured.parameters, tool.preflight)
                self._tools[tool.name] = captured
                handler = partial(self._execute, captured)
                # Admission must bind the provider's effective invocation before the
                # authorization wrapper starts. Share the registry's partial-override
                # inspection; invoke the original provider unchanged after admission.
                handler.__signature__ = inspect.signature(_signature_target(captured.execute))
                definitions.append((tool.name, tool.description, captured.parameters,
                                    handler))
        except BaseException as primary:
            try:
                _close_catalogue_reader(reader)
            except BaseException as cleanup:
                raise primary from cleanup
            raise
        else:
            _close_catalogue_reader(reader)
        observe = self._observe if any(tool.settled is not None for tool in self._tools.values()) else observations
        if observe is not observations and not isinstance(observations, ToolObservations):
            raise TypeError("settlement requires shared ToolObservations")
        self._registry = ToolRegistry(observe=observe)
        self._registry.register_many(definitions)

    def specifications(self) -> list[dict]:
        return self._registry.specifications()

    @contextmanager
    def bind_stream(self, runner):
        """Authorize this live owner relationship around one serialized run.

        Only a turn created inside this context can retain its publication
        obligation during dispatch. This is not restart authority or a lease.
        """
        from plaino.streaming_store import DurableStreamingTurnRunner

        if (not isinstance(runner, DurableStreamingTurnRunner)
                or runner.store is not self.store or runner.tools is not self
                or runner.tool_observations is not self.observations):
            raise ValueError("stream owner must share world tools, store and observations")
        if self._stream_owner is not None or self._context is not None:
            raise WorldDispatchError("dispatch_in_progress")
        self._stream_owner = {turn["turn_id"] for turn in self.store.recover(self.session_id)}
        try:
            yield self
        finally:
            self._stream_owner = None

    def _active_publication(self, events, attempt):
        """Validate the one live publication obligation, never just its label."""
        if self._stream_owner is None:
            return None
        turns = self.store.recover(self.session_id)
        fresh = [turn for turn in turns if turn["turn_id"] not in self._stream_owner]
        if len(fresh) != 1 or fresh[0]["turn_id"] != attempt["turn_id"]:
            raise WorldDispatchError("needs_reconciliation")
        turn = fresh[0]
        turn_id = turn["turn_id"]
        proposal = turn["request"]
        owned = [event for event in events if event["turn_id"] == turn_id]
        attempts = [event for event in owned if event["type"] == "attempt"]
        markers = [event for event in attempts if event["data"].get("type") == "stream_publication"]
        if (proposal.get("schema") != "plaino.streaming.proposal/1"
                or turn["response"] is not None or len(markers) != 1 or len(attempts) < 3):
            raise WorldDispatchError("needs_reconciliation")
        initial, marker = attempts[0], markers[0]
        if (initial["data"] != {"type": "model_request", "name": "responses.stream",
                               "call_id": f"{turn_id}:model:0", "arguments": proposal.get("request")}
                or proposal.get("request", {}).get("stream") is not True
                or proposal.get("request", {}).get("tools") != self.specifications()
                or attempts[1] != marker
                or marker["data"] != {"type": "stream_publication", "name": "stream.publish",
                                      "call_id": f"{turn_id}:publication",
                                      "arguments": {"model_effect_id": initial["effect_id"]}}
                or any(e["type"] == "observation" and e["effect_id"] == marker["effect_id"] for e in owned)
                or marker["id"] >= attempt["id"]):
            raise WorldDispatchError("needs_reconciliation")
        # The latest model completion must actually propose this exact call.
        models = [event for event in attempts if event["data"].get("type") == "model_request"
                  and event["id"] < attempt["id"]]
        model = models[-1]
        observations = [e for e in owned if e["type"] == "observation"
                        and e["effect_id"] == model["effect_id"] and e["id"] < attempt["id"]]
        if len(observations) != 1:
            raise WorldDispatchError("needs_reconciliation")
        observation = observations[0]["data"]
        raw = observation.get("raw_evidence")
        output = None
        if type(raw) is list:
            completed = [e.get("response", {}) for e in raw
                         if type(e) is dict and e.get("type") == "response.completed"]
            if len(completed) == 1 and type(completed[0].get("output")) is list:
                output = completed[0]["output"]
        if (observation.get("schema") != "plaino.streaming.observation/1"
                or observation.get("status") != "completed" or observation.get("terminal_status") != "completed"
                or len(completed) != 1 or completed[0].get("status") != "completed" or output is None
                or attempt["data"].get("status") != "completed"
                or _encoded([item for item in output if isinstance(item, dict)
                             and item.get("call_id") == attempt["data"]["call_id"]]) != _encoded([attempt["data"]])):
            raise WorldDispatchError("needs_reconciliation")
        # Even fully observed but unpublished abandoned streams need the owner's
        # explicit reconciliation. An observation alone cannot grant reentry.
        for earlier in turns:
            if (earlier["turn_id"] == turn_id or earlier["response"] is not None
                    or earlier["request"].get("schema") != "plaino.streaming.proposal/1"):
                continue
            if (any(e["status"] == "unknown" for e in earlier["effects"])
                    or not any(e["tool_call"].get("type") == "stream_reconciliation"
                               and isinstance(e["result"], dict)
                               and e["result"].get("schema") == "plaino.streaming.reconciliation/1"
                               for e in earlier["effects"])):
                raise WorldDispatchError("needs_reconciliation")
        return {"turn_id": turn_id, "effect_id": marker["effect_id"],
                "model_effect_id": initial["effect_id"]}

    def proposal(self, name: str, arguments: Mapping) -> PermissionProposal:
        """Pure exact-call scope for authenticated host grant creation.

        Permission names are opaque: the registered name plus a digest binds
        provider configuration, schema, effect and exact JSON argument values.
        A plain conversation/tool grant deliberately does not match this scope.
        """
        tool = self._tools[name]
        return _permission(self.session_id, name, tool.binding, tool.parameters, tool.effect, arguments)

    def inspect_admission(self, row: Mapping, *, turn_id: str, effect_id: str, max_effects: int) -> WorldAdmission:
        """Inspect under host serialization; two journal reads are not one snapshot."""
        if self._context is not None or self._stream_owner is not None:
            raise WorldDispatchError("dispatch_in_progress")
        try:
            pending = inspect_pending_dispatch(row, session_id=self.session_id, turn_id=turn_id,
                                               effect_id=effect_id, max_effects=max_effects)
            encoded = _encoded(row)
            current, = self.store.recovery_page(self.session_id, after_id=row["id"]-1, upper_id=row["id"],
                                                 limit=1, max_effects=max_effects, max_bytes=len(encoded))["rows"]
            if _encoded(current) != encoded or pending.handler_started is False:
                raise ValueError("stale or inconsistent selection")
            tool = self._tools[pending.tool_call["name"]]
            arguments = json.loads(pending.tool_call["arguments"], object_pairs_hook=_pairs)
            permission = self.proposal(tool.name, arguments)
            _arguments(arguments, tool.parameters)
            receipt = self.grants.get_receipt(effect_id, pending.call_id)
            if (receipt is None or receipt.attempt_id != effect_id or receipt.call_id != pending.call_id
                    or receipt.grant.proposal != permission):
                raise ValueError("missing or mismatched receipt")
            effects, admission_id = current["effects"], effect_id + ":world-admission"
            ids = [entry["effect_id"] for entry in effects]
            position = ids.index(effect_id)
            matches = [entry for entry in effects if _linked_admission(entry, pending, admission_id)]
            publication = _publication_link(current, pending, position, tool, matches[0] if matches else None)
            report = WorldAdmission(**asdict(pending), receipt=receipt)
            if matches:
                admission, = matches
                call, result = admission["tool_call"], admission["result"]
                expected = _admission_call(tool.name, tool.binding, arguments, receipt, call["arguments"]["claim"]["claimed_at"], publication)
                if admission["effect_id"] != admission_id or ids.index(admission_id) <= position or _encoded(call) != _encoded(expected):
                    raise ValueError("inconsistent admission attempt")
                if result is not None and _encoded(result) != _encoded(dict(type="world_admission", evidence=expected["arguments"])):
                    raise ValueError("inconsistent admission observation")
                position = ids.index(admission_id)
                report = replace(report, admission_effect_id=admission_id,
                                 state="admission_pending" if result is None else "admission_observed")
            if (pending.diagnostic_effect_id and ids.index(pending.diagnostic_effect_id) <= position
                    or pending.phase == "completed" and report.state != "admission_observed"):
                raise ValueError("inconsistent dispatch diagnostic")
            return report
        except (LookupError, ValueError, TypeError, AttributeError, OverflowError, RecursionError, TurnError):
            raise ValueError("invalid or inconsistent pending world admission") from None

    def dispatch(self, call: dict) -> dict:
        """Dispatch only the matching unresolved attempt already held by the owner."""
        if self._context is not None:
            raise WorldDispatchError("dispatch_in_progress")
        call = _capture(call)
        events = self.store.events(self.session_id)
        attempts = [event for event in events if event["type"] == "attempt"
                    and event["data"].get("call_id") == call.get("call_id")]
        if len(attempts) != 1 or attempts[0]["data"] != call:
            raise WorldDispatchError("missing_owned_attempt")
        attempt = attempts[0]
        observed = {event["effect_id"] for event in events if event["type"] == "observation"}
        if attempt["effect_id"] in observed:
            raise WorldDispatchError("already_observed")
        publication = self._active_publication(events, attempt)
        allowed = {attempt["effect_id"]}
        if publication is not None:
            allowed.add(publication["effect_id"])
        if any(event["effect_id"] not in allowed and event["effect_id"] not in observed
               for event in events if event["type"] == "attempt"):
            raise WorldDispatchError("needs_reconciliation")
        # Durable admission evidence also fences re-entry after a lost outcome.
        evidence_id = attempt["effect_id"] + ":world-admission"
        if any(event["effect_id"] == evidence_id for event in events):
            raise WorldDispatchError("needs_reconciliation")
        # The grant transaction may have committed before the admission journal
        # write (or its acknowledgement) failed. A receipt alone cannot settle
        # that original attempt, even if the host now selects different authority.
        if self.grants.get_receipt(attempt["effect_id"], call["call_id"]) is not None:
            raise WorldDispatchError("needs_reconciliation")
        self._context = (attempt, evidence_id, call, publication)
        try:
            return self._registry.dispatch(call)
        except BaseException as error:
            if self._failed_terminal is None:
                raise
            if publication is None:
                terminal = deepcopy(self._failed_terminal)
                diagnostic_id = attempt["effect_id"] + ":dispatch-observation"
                try:
                    self.store.record_attempt(attempt["turn_id"], diagnostic_id, {
                        "type": "dispatch_observation", "name": "tools.dispatch.observation",
                        "call_id": f"{attempt['turn_id']}:dispatch:{attempt['effect_id']}",
                        "arguments": {"effect_id": attempt["effect_id"], "observation": terminal},
                    })
                    self.store.record_observation(attempt["turn_id"], diagnostic_id, terminal)
                except BaseException as retention:
                    raise error from retention
            if isinstance(error, ObservationError):
                raise ObservationError(self._failed_terminal) from error.__cause__
            raise
        finally:
            self._failed_terminal = self._settlement = self._context = None

    def _observe(self, event):
        if event["phase"] == "completed" and self._settlement is not None:
            try:
                verdict = self._settlement(deepcopy(event["call"]), deepcopy(event["result"]))
                if (inspect.iscoroutine(verdict)
                        and inspect.getcoroutinestate(verdict) == inspect.CORO_CREATED):
                    verdict.close()
            except BaseException as failure:
                try:
                    self._deliver_unsettled(event)
                except BaseException as delivery:
                    raise failure from delivery
                raise
            if verdict is not True:
                return self._deliver_unsettled(event)
        return self.observations(event)

    def _deliver_unsettled(self, event):
        terminal = {**event, "phase": "failed", "registry_observation": deepcopy(event)}
        self._failed_terminal = deepcopy(terminal)
        try:
            return self.observations(deepcopy(terminal))
        except BaseException:
            recorded = self.observations.events()
            if not any(item.get("call") == terminal["call"] and item.get("phase") in ("completed", "failed")
                       for item in recorded):
                ToolObservations.__call__(self.observations, terminal)
            raise

    def _execute(self, tool: WorldTool, /, **arguments):
        attempt, evidence_id, call, publication = self._context
        arguments = _capture(arguments)
        if self._cancellation is not None and self._cancellation.requested:
            return _refusal("cancelled")
        try:
            self._preflight(tool, arguments)
        except WorldPreconditionError as error:
            return _refusal(error.code)
        selection = self._select_grant(deepcopy(call))
        if self._cancellation is not None and self._cancellation.requested:
            return _refusal("cancelled")
        if selection is None:
            return _refusal("no_grant")
        if not isinstance(selection, GrantSelection):
            raise TypeError("select_grant must return GrantSelection or None")
        proposal = self.proposal(tool.name, arguments)
        try:
            claim = self.grants.claim(
                selection.grant_id, proposal, expected_revision=selection.revision,
                attempt_id=attempt["effect_id"], call_id=call["call_id"], now=self._clock(),
            )
        except GrantConflict:
            return _refusal("stale_grant_revision")
        except KeyError:
            return _refusal("no_grant")
        if not claim.allowed:
            return _refusal(claim.reason)
        evidence = {
            "schema": "plaino.world.admission/1", "effect_id": attempt["effect_id"],
            "attempt_id": attempt["effect_id"], "call_id": call["call_id"],
            "tool": tool.name, "binding": tool.binding, "arguments": arguments,
            "permission": asdict(proposal), "claim": asdict(claim.receipt),
        }
        if publication is not None:
            evidence["active_publication"] = publication
        self.store.record_attempt(attempt["turn_id"], evidence_id, {
            "type": "world_admission", "name": "world.admission",
            "call_id": evidence_id, "arguments": evidence,
        })
        self.store.record_observation(attempt["turn_id"], evidence_id, {
            "type": "world_admission", "evidence": evidence,
        })
        if self._cancellation is not None and self._cancellation.requested:
            return _refusal("cancelled")
        # Persistence/observers can take time. Recheck current provider conditions
        # after that boundary. The provider still owns its final native check.
        try:
            self._preflight(tool, arguments)
        except WorldPreconditionError as error:
            return _refusal(error.code)
        current = self.grants.get(selection.grant_id)
        if current.grant.revoked_at is not None:
            return _refusal("revoked")
        # authorize cannot re-admit a consumed one-use grant. Check its committed
        # receipt's lifecycle without creating another claim or clearing use.
        lifecycle = authorize(proposal, permission=replace(current.grant, consumed_at=None),
                              now=self._clock())
        if not lifecycle.allowed:
            return _refusal(lifecycle.reason)
        if current.revision != claim.revision:
            return _refusal("stale_grant_revision")
        # The host clock and lifecycle reads can also request cancellation. This
        # is the last cooperative checkpoint; execute owns any later outcome.
        if self._cancellation is not None and self._cancellation.requested:
            return _refusal("cancelled")
        try:
            result = tool.execute(**deepcopy(arguments))
        except WorldPreconditionError as error:
            # Only the provider can establish that its final native check refused
            # before a consequence. Preserve that fact as a settled refusal.
            return _refusal(error.code)
        self._settlement = tool.settled
        return result

    @staticmethod
    def _preflight(tool, arguments):
        returned = tool.preflight(**deepcopy(arguments))
        if returned is not None:
            if inspect.iscoroutine(returned):
                returned.close()
            raise TypeError("preflight must complete synchronously and return None")
