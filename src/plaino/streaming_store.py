"""Durable streamed turns with explicit bounded tool continuation, without replay."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass
import inspect
import json
import math
import time
import uuid

from .cancellation import CancellationRequested
from .session import (
    ToolObservations, TurnError, _pending_context_turns, _preflight_calls,
    _prepare_submission, prepare_conversation_history,
)
from .store import TurnStore, _compact_json_bytes
from .streaming_turn import (
    StreamingTurn, StreamingTurnLimits, StreamingTurnResult, _validate_cancellation,
    _validate_on_output,
)
from .tools import ObservationError


_PROPOSAL = "plaino.streaming.proposal/1"
_OBSERVATION = "plaino.streaming.observation/1"
_RECONCILIATION = "plaino.streaming.reconciliation/1"
_PUBLICATION = "plaino.session.turn/1"


def _check_cancellation(token):
    if token is None:
        return
    checkpoint = getattr(token, "checkpoint", None)
    if callable(checkpoint):
        checkpoint()
        return
    is_set = getattr(token, "is_set", None)
    if (callable(is_set) and is_set()) or (callable(token) and token()):
        raise CancellationRequested("cancelled")


def _snapshot(value, max_chars):
    """Bound traversal before encoding; never include contents in errors."""
    nodes, chars = 0, 0

    def visit(item, depth):
        nonlocal nodes, chars
        nodes += 1
        if depth > 64 or nodes > 200_000:
            raise ValueError("stored evidence exceeds structure budget")
        if type(item) is str:
            chars += len(item)
            if chars > max_chars:
                raise ValueError("stored evidence exceeds character budget")
            # ASCII escaping must not admit surrogates that TurnStore rejects,
            # or turn an explicit surrogate pair into different retained text.
            try:
                item.encode("utf-8", errors="strict")
            except UnicodeEncodeError:
                raise ValueError("stored evidence must contain only valid Unicode scalar values") from None
        elif item is None or type(item) is bool:
            pass
        elif type(item) is int:
            if item.bit_length() > max_chars * 4:
                raise ValueError("stored evidence exceeds character budget")
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError("stored evidence must contain finite JSON values")
        elif type(item) is list:
            for child in item:
                visit(child, depth + 1)
        elif type(item) is dict:
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError("stored evidence keys must be strings")
                visit(key, depth + 1)
                visit(child, depth + 1)
        else:
            raise ValueError("stored evidence must contain only JSON values")
        if chars > max_chars:
            raise ValueError("stored evidence exceeds character budget")

    visit(value, 0)
    encoded = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    if len(encoded) > max_chars:
        raise ValueError("stored evidence exceeds character budget")
    return json.loads(encoded)


def _name(value, label):
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise ValueError(f"{label} must be a nonempty string of at most 512 characters")


@dataclass(frozen=True, slots=True)
class DurableStreamingTurnResult:
    turn_id: str
    effect_id: str
    stream_result: StreamingTurnResult
    publication: dict


class DurableStreamingTurnError(RuntimeError):
    """A stopped boundary, with detached evidence but no claimed publication."""

    def __init__(self, code, *, turn_id=None, effect_id=None, stream_result=None,
                 pending_observation=None, evidence_write_failed=False):
        super().__init__(f"{code}; inspect durable recovery before submitting another turn")
        self.code = code
        self.turn_id = turn_id
        self.effect_id = effect_id
        self.stream_result = stream_result
        self.pending_observation = pending_observation
        self.evidence_write_failed = evidence_write_failed


class DurableStreamingTurnRunner:
    """Compose StreamingTurn and TurnStore with atomic SQLite publication.

    Create sessions explicitly. Serialize runs/reconciliation within a session;
    different sessions may use independent connections to the same database.
    Construction, recovery and reconciliation never open a provider request.
    """

    def __init__(self, client, store: TurnStore, *, tools=None, tool_observations=None, limits=None,
                 max_request_chars=1_000_000, max_stored_chars=8_000_000,
                 clock=time.monotonic, include_usage_details: bool = False):
        if type(include_usage_details) is not bool:
            raise TypeError("include_usage_details must be a bool")
        self.include_usage_details = include_usage_details
        if not callable(getattr(client, "stream", None)):
            raise TypeError("client must provide stream(payload)")
        if not isinstance(store, TurnStore):
            raise TypeError("store must be a SQLite TurnStore")
        if tools is not None and any(not callable(getattr(tools, name, None))
                                     for name in ("specifications", "dispatch")):
            raise TypeError("tools must provide specifications() and dispatch(call)")
        if tool_observations is not None and not isinstance(tool_observations, ToolObservations):
            raise TypeError("tool_observations must be ToolObservations or None")
        self.tools, self.tool_observations = tools, tool_observations
        self.limits = limits if limits is not None else StreamingTurnLimits()
        if not isinstance(self.limits, StreamingTurnLimits):
            raise TypeError("limits must be StreamingTurnLimits")
        for value in (max_request_chars, max_stored_chars):
            if type(value) is not int or value < 1:
                raise ValueError("storage budgets must be positive integers")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.client, self.store, self.clock = client, store, clock
        self.max_request_chars, self.max_stored_chars = max_request_chars, max_stored_chars

    def recover(self, session_id):
        """Read only: unpublished streams require explicit reconciliation too."""
        turns = self.store.recover(session_id)
        for turn in turns:
            self._classify_recovery(turn)
        return turns

    def recovery_page(self, session_id, *, limit, max_effects, max_bytes,
                      after_id=0, upper_id=None):
        """Read a bounded store page, charging bytes for classified row objects.

        The store owns validation, complete-record admission and the read
        snapshot. Classification uses only detached evidence from that snapshot;
        page completion never authorizes new work.
        """
        page = self.store.recovery_page(
            session_id, limit=limit, max_effects=max_effects, max_bytes=max_bytes,
            after_id=after_id, upper_id=upper_id,
        )
        remaining = max_bytes
        for turn in page["rows"]:
            self._classify_recovery(turn)
            remaining -= _compact_json_bytes(turn)
            if remaining < 0:
                raise ValueError("recovery page exceeds max_bytes")
        return page

    @staticmethod
    def _classify_recovery(turn):
        if turn["request"].get("schema") != _PROPOSAL or turn["status"] == "published":
            return
        reconciled = any(
            effect["tool_call"].get("type") == "stream_reconciliation"
            and isinstance(effect["result"], dict)
            and effect["result"].get("schema") == _RECONCILIATION
            for effect in turn["effects"]
        )
        if reconciled and all(effect["status"] == "observed" for effect in turn["effects"]):
            turn["status"] = "reconciled"
            return
        turn["status"] = "needs_reconciliation"
        turn["unknown"] = "model_or_evidence" if any(
            effect["status"] == "unknown"
            and effect["tool_call"].get("type") != "stream_publication"
            for effect in turn["effects"]
        ) else "publication"

    def reconcile(self, session_id, turn_id, evidence):
        """Explicitly record caller-established facts; never replay or publish.

        The caller must establish the earlier request/publication outcome before
        invoking this operation. Evidence is retained, not interpreted as proof
        of remote quiescence by this runner.
        """
        if type(evidence) is not dict or not evidence:
            raise ValueError("reconciliation requires a nonempty evidence object")
        observation = _snapshot({"schema": _RECONCILIATION, "evidence": evidence},
                                self.max_request_chars)
        turn = next((t for t in self.recover(session_id) if t["turn_id"] == turn_id), None)
        if turn is None or turn["request"].get("schema") != _PROPOSAL:
            raise ValueError("unknown streamed turn in this session")
        if turn["status"] != "needs_reconciliation":
            raise ValueError("streamed turn does not require reconciliation")
        # Admit the marker BEFORE discharging earlier attempts. Ordinary runners
        # must see an unobserved attempt until the last reconciliation commit.
        marker = uuid.uuid4().hex
        self.store.record_attempt(turn_id, marker, {
            "type": "stream_reconciliation", "name": "stream.reconcile",
            "call_id": f"{turn_id}:reconcile:{marker}", "arguments": {},
        })
        for effect in turn["effects"]:
            if effect["status"] == "unknown":
                self.store.record_observation(turn_id, effect["effect_id"], observation)
        self.store.record_observation(turn_id, marker, observation)

    def _publish(self, turn_id, publication_id, publication, cancellation):
        """Resolve the local publication attempt and publish in one transaction.

        TurnStore's public writes each commit independently. Its SQLite schema
        and connection are used here specifically to keep generic event-based
        admission fenced until the assistant record exists. No provider I/O is
        performed under this transaction; terminal evidence is already durable.
        """
        encoded = json.dumps(publication, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        receipt = json.dumps({"type": "stream_publication_recorded"}, separators=(",", ":"))
        connection = self.store._connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            turn = connection.execute(
                "SELECT session_id, response_json FROM turns WHERE turn_id = ?", (turn_id,),
            ).fetchone()
            if turn is None or turn["response_json"] is not None:
                raise ValueError("streamed turn is absent or already published")
            fence = connection.execute(
                "SELECT result_json, tool_call_json FROM effects WHERE turn_id = ? AND effect_id = ?",
                (turn_id, publication_id),
            ).fetchone()
            if (fence is None or fence["result_json"] is not None
                    or json.loads(fence["tool_call_json"]).get("type") != "stream_publication"):
                raise ValueError("streamed turn requires its unobserved publication attempt")
            if connection.execute(
                "SELECT 1 FROM effects WHERE turn_id = ? AND effect_id != ? AND result_json IS NULL",
                (turn_id, publication_id),
            ).fetchone():
                raise ValueError("cannot publish a turn with an unobserved model or evidence attempt")
            # Recheck after acquiring the writer lock, at the consequence.
            _check_cancellation(cancellation)
            connection.execute("UPDATE effects SET result_json = ? WHERE effect_id = ?",
                               (receipt, publication_id))
            connection.execute(
                "INSERT INTO events(session_id, turn_id, effect_id, kind, payload_json) "
                "VALUES (?, ?, ?, 'observation', ?)",
                (turn["session_id"], turn_id, publication_id, receipt),
            )
            connection.execute("UPDATE turns SET response_json = ? WHERE turn_id = ?", (encoded, turn_id))
            connection.execute("INSERT INTO messages(session_id, role, content) VALUES (?, 'assistant', ?)",
                               (turn["session_id"], encoded))
            connection.execute(
                "INSERT INTO events(session_id, turn_id, kind, payload_json) VALUES (?, ?, 'published', ?)",
                (turn["session_id"], turn_id, encoded),
            )
            connection.commit()
        except BaseException:
            connection.rollback()
            raise

    def _history(self, session_id):
        return prepare_conversation_history(self.store.messages(session_id))

    def _observation(self, result):
        return _snapshot({
            "schema": _OBSERVATION, "status": result.status,
            "terminal_status": result.terminal_status, "response_id": result.response_id,
            "raw_evidence": list(result.raw_evidence),
            "output_events": [asdict(event) for event in result.output_events],
            "telemetry": result.telemetry, "error": result.error,
            "cleanup_error": result.cleanup_error,
        }, self.max_stored_chars)

    def _retain_unknown(self, turn_id, effect_id, observation):
        """Retain partial diagnostics separately; do not settle the request."""
        evidence_id = uuid.uuid4().hex
        self.store.record_attempt(turn_id, evidence_id, {
            "type": "stream_evidence", "name": "stream.evidence",
            "call_id": f"{turn_id}:evidence:{evidence_id}",
            "arguments": {"model_effect_id": effect_id, "observation": observation},
        })
        self.store.record_observation(turn_id, evidence_id, {"type": "stream_evidence_recorded"})

    def _dispatch(self, turn_id, effect_id, call, cancellation):
        """Preserve terminal facts separately if the attempted consequence is unknown."""
        pending, cursor = None, None
        try:
            _check_cancellation(cancellation)
            cursor = len(self.tool_observations.events())
            outcome = _snapshot(self.tools.dispatch(_snapshot(call, self.max_request_chars)),
                                self.max_request_chars)
            observed = self.tool_observations.events()[cursor:]
            pending = {"result": outcome, "observations": observed}
            terminal = [event for event in observed
                        if event.get("phase") in ("completed", "failed")]
            if (type(outcome) is not dict or outcome.get("type") != "function_call_output"
                    or outcome.get("call_id") != call["call_id"]
                    or type(outcome.get("output")) is not str
                    or len(terminal) != 1 or terminal[0].get("call") != {
                        key: call[key] for key in ("call_id", "name", "arguments")}
                    or terminal[0].get("result") != outcome
                    or type(terminal[0].get("handler_started")) is not bool
                    or (terminal[0]["phase"] == "completed" and not terminal[0]["handler_started"])):
                raise DurableStreamingTurnError("needs_reconciliation")
            pending = _snapshot({"result": outcome, "dispatch": terminal[0]}, self.max_stored_chars)
            if terminal[0]["phase"] == "failed" and terminal[0]["handler_started"]:
                raise DurableStreamingTurnError("needs_reconciliation")
            self.store.record_observation(turn_id, effect_id, pending)
            return outcome
        except BaseException as error:
            # A failed terminal write or handler failure cannot discharge the
            # original attempt. Diagnostics are a distinct, non-executing fact.
            evidence_write_failed = False
            if isinstance(error, ObservationError):
                pending = {"dispatch": error.observation}
            elif pending is None and cursor is not None:
                try:
                    pending = {"observations": self.tool_observations.events()[cursor:]}
                except Exception:
                    evidence_write_failed = True
            if pending is not None:
                try:
                    pending = _snapshot(pending, self.max_stored_chars)
                    evidence_id = uuid.uuid4().hex
                    self.store.record_attempt(turn_id, evidence_id, {
                        "type": "dispatch_observation", "name": "tools.dispatch.observation",
                        "call_id": f"{turn_id}:dispatch:{effect_id}",
                        "arguments": {"effect_id": effect_id, "observation": pending},
                    })
                    self.store.record_observation(turn_id, evidence_id, pending)
                except Exception:
                    evidence_write_failed = True
            if not isinstance(error, Exception):
                raise
            raise DurableStreamingTurnError(
                "cancelled" if isinstance(error, CancellationRequested) else "needs_reconciliation",
                turn_id=turn_id, effect_id=effect_id, pending_observation=pending,
                evidence_write_failed=evidence_write_failed,
            ) from error

    def run(self, session_id, user_input, *, model="gpt-4.1",
            instructions: str | None = None, prepared_context=None, authority=None,
            cancellation=None, max_tool_rounds=8, on_output=None,
            approve_tool_batch: Callable[[tuple[dict, ...]], bool] | None = None):
        """Optionally require exact True for a detached tuple of calls before each tool round."""
        _validate_on_output(on_output)
        if approve_tool_batch is not None and not callable(approve_tool_batch):
            raise TypeError("approve_tool_batch must be callable or None")
        if type(max_tool_rounds) is not int or max_tool_rounds < 0:
            raise ValueError("max_tool_rounds must be a nonnegative integer")
        if instructions is not None:
            if not isinstance(instructions, str):
                raise TypeError("instructions must be a string or None") from None
            # Capture string contents, bypassing subclass display/iteration hooks.
            instructions = str.__str__(instructions)
            if any(0xD800 <= ord(character) <= 0xDFFF for character in instructions):
                raise ValueError("strings must contain only Unicode scalar values") from None
        _name(session_id, "session_id")
        _name(model, "model")
        if not isinstance(user_input, str):
            raise TypeError("user_input must be a string")
        context = _prepare_submission(prepared_context, authority, session_id, user_input,
                                      model, instructions, self.max_request_chars)
        if (any(turn["status"] == "needs_reconciliation" for turn in self.recover(session_id))
                or _pending_context_turns(self.store.events(session_id))):
            raise DurableStreamingTurnError("needs_reconciliation")
        request = ({"model": model, "input": [*self._history(session_id),
                                             {"role": "user", "content": user_input}]}
                   if context is None else context["request"])
        request = {**request, "stream": True}
        if instructions is not None:
            request["instructions"] = instructions
        definitions = None if self.tools is None else _snapshot(
            self.tools.specifications(), self.max_request_chars)
        if definitions is not None:
            request["tools"] = definitions
        request = _snapshot(request, self.max_request_chars)
        current_instructions = request.get("instructions")
        proposal = {"schema": _PROPOSAL, "request": request, "limits": asdict(self.limits)}
        if self.include_usage_details:
            proposal["include_usage_details"] = True
        if context is not None:
            proposal["context"] = context
        if self.tools is not None:
            proposal["max_tool_rounds"] = max_tool_rounds
        proposal = _snapshot(proposal, self.max_stored_chars)
        turn_id, effect_id, publication_id = (uuid.uuid4().hex for _ in range(3))
        stream, observation, publication = None, None, None
        responses, rounds, seen = [], [], set()
        tool_calls = 0
        stage = "proposal_write_failed"
        try:
            self.store.begin_turn(session_id, turn_id, proposal)
            stage = "attempt_write_failed"
            self.store.record_attempt(turn_id, effect_id, {
                "type": "model_request", "name": "responses.stream",
                "call_id": f"{turn_id}:model:0", "arguments": request,
            })
            self.store.record_attempt(turn_id, publication_id, {
                "type": "stream_publication", "name": "stream.publish",
                "call_id": f"{turn_id}:publication", "arguments": {"model_effect_id": effect_id},
            })
            while True:
                # Even an eager client cannot send before the attempt commits.
                stage = "stream_unknown"
                if self.tools is not None:
                    _validate_cancellation(cancellation)
                    _check_cancellation(cancellation)
                stream = StreamingTurn(self.client, request, turn=turn_id, origin=effect_id,
                                       limits=self.limits, clock=self.clock, cancellation=cancellation,
                                       include_usage_details=self.include_usage_details,
                                       on_output=on_output)
                result = stream.run()
                observation = self._observation(result)
                if result.status != "completed" or result.terminal_status != "completed":
                    raise DurableStreamingTurnError("stream_unknown")
                response = next(event["response"] for event in result.raw_evidence
                                if event.get("type") == "response.completed")
                stage = "observation_write_failed"
                self.store.record_observation(turn_id, effect_id, observation)
                responses.append(response)
                rounds.append({"round": len(rounds), "effect_id": effect_id,
                               "request": request, "stream": observation})
                # Validate the complete terminal batch before any dispatch.
                if self.tools is not None and any(
                    item.get("type") == "custom_tool_call" for item in response["output"]
                ):
                    stage = "unsupported_tool"
                    raise DurableStreamingTurnError(stage)
                stage = "invalid_response"
                if any(item.get("type") == "message" and (
                    item.get("role") != "assistant" or item.get("status") != "completed"
                ) for item in response["output"]):
                    raise ValueError("stream publication requires completed assistant messages")
                calls = [item for item in response["output"] if item.get("type") == "function_call"]
                if self.tools is None or not calls:
                    break
                stage = "tool_limit"
                if len(rounds) > max_tool_rounds:
                    raise DurableStreamingTurnError(stage)
                stage = "invalid_call"
                calls = _snapshot(calls, self.max_request_chars)
                _preflight_calls(calls, seen)
                if any(call.get("status") != "completed" for call in calls):
                    raise DurableStreamingTurnError(stage)
                stage = "missing_tool_observations"
                if self.tool_observations is None:
                    raise DurableStreamingTurnError(stage)
                if approve_tool_batch is not None:
                    stage = "tool_batch_decision_failed"
                    _check_cancellation(cancellation)
                    decision = approve_tool_batch(tuple(deepcopy(calls)))
                    if decision is not True:
                        if (inspect.iscoroutine(decision)
                                and inspect.getcoroutinestate(decision) == inspect.CORO_CREATED):
                            decision.close()
                        stage = "tool_batch_declined"
                        raise DurableStreamingTurnError(stage)
                continuation = []
                for call in calls:
                    _check_cancellation(cancellation)
                    tool_effect_id = uuid.uuid4().hex
                    stage = "attempt_write_failed"
                    self.store.record_attempt(turn_id, tool_effect_id, call)
                    stage = "tool_dispatch"
                    outcome = self._dispatch(turn_id, tool_effect_id, call, cancellation)
                    tool_calls += 1
                    seen.add(call["call_id"])
                    continuation.append(outcome)
                request = {"model": model, "stream": True,
                           "previous_response_id": response["id"], "input": continuation,
                           "tools": definitions}
                if current_instructions is not None:
                    request["instructions"] = current_instructions
                request = _snapshot(request, self.max_request_chars)
                stream, observation = None, None
                effect_id = uuid.uuid4().hex
                stage = "attempt_write_failed"
                self.store.record_attempt(turn_id, effect_id, {
                    "type": "model_request", "name": "responses.stream",
                    "call_id": f"{turn_id}:model:{len(rounds)}", "arguments": request,
                })
            stage = "publication_write_failed"
            messages = [{"role": "user", "content": user_input}]
            selected = {}
            for output in result.output_events:
                if output.event.kind == "assistant" and output.event.complete:
                    selected.setdefault(output.output_index, []).append(output.event.text)
            messages.extend({"role": "assistant", "content": "".join(parts)}
                            for parts in selected.values())
            telemetry = result.telemetry
            if self.tools is not None:
                telemetry = {
                    "status": "completed", "response_count": len(rounds), "tool_calls": tool_calls,
                    "response_ids": [item["id"] for item in responses],
                    "rounds": [{"round": item["round"], "effect_id": item["effect_id"],
                                "response_id": item["stream"]["response_id"],
                                "telemetry": item["stream"]["telemetry"]} for item in rounds],
                    "usage": {key: (None if any(item["stream"]["telemetry"]["usage"][key] is None
                                               for item in rounds) else
                                    sum(item["stream"]["telemetry"]["usage"][key] for item in rounds))
                              for key in result.telemetry["usage"]},
                }
            publication = {
                "schema": _PUBLICATION, "messages": messages, "responses": responses,
                "output": response["output"], "telemetry": telemetry,
                "requested_model": model, "stream": observation, "effect_id": effect_id,
            }
            if self.tools is not None:
                publication["rounds"] = rounds
            publication = _snapshot(publication, self.max_stored_chars)
            self._publish(turn_id, publication_id, publication, cancellation)
            return DurableStreamingTurnResult(turn_id, effect_id, result, publication)
        except BaseException as error:
            result = stream.result if stream is not None else None
            evidence_write_failed = False
            if isinstance(error, CancellationRequested):
                stage = "cancelled"
            if stage == "tool_dispatch" and isinstance(error, DurableStreamingTurnError):
                error.stream_result = result
                raise
            if isinstance(error, TurnError) and stage != "tool_batch_decision_failed":
                stage = error.code
            # Interrupts keep their original type. Best-effort diagnostics never
            # discharge the stable model attempt or authorize later work.
            if result is not None and stage in ("stream_unknown", "observation_write_failed"):
                try:
                    observation = observation if observation is not None else self._observation(result)
                    self._retain_unknown(turn_id, effect_id, observation)
                except Exception:
                    evidence_write_failed = True
            if not isinstance(error, Exception):
                raise
            raise DurableStreamingTurnError(
                stage, turn_id=turn_id, effect_id=effect_id, stream_result=result,
                pending_observation=publication if stage in ("publication_write_failed", "cancelled") else observation,
                evidence_write_failed=evidence_write_failed,
            ) from error
