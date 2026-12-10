"""Optional durable ownership of one streamed model attempt, without replay."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import time
import uuid

from .cancellation import CancellationRequested
from .store import TurnStore
from .streaming_turn import StreamingTurn, StreamingTurnLimits, StreamingTurnResult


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

    def __init__(self, client, store: TurnStore, *, limits=None,
                 max_request_chars=1_000_000, max_stored_chars=8_000_000,
                 clock=time.monotonic):
        if not callable(getattr(client, "stream", None)):
            raise TypeError("client must provide stream(payload)")
        if not isinstance(store, TurnStore):
            raise TypeError("store must be a SQLite TurnStore")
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
            if turn["request"].get("schema") != _PROPOSAL or turn["status"] == "published":
                continue
            reconciled = any(
                effect["tool_call"].get("type") == "stream_reconciliation"
                and isinstance(effect["result"], dict)
                and effect["result"].get("schema") == _RECONCILIATION
                for effect in turn["effects"]
            )
            if reconciled and all(e["status"] == "observed" for e in turn["effects"]):
                turn["status"] = "reconciled"
                continue
            turn["status"] = "needs_reconciliation"
            turn["unknown"] = "model_or_evidence" if any(
                e["status"] == "unknown"
                and e["tool_call"].get("type") != "stream_publication"
                for e in turn["effects"]
            ) else "publication"
        return turns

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
        history = []
        for row in self.store.messages(session_id):
            receipt = None
            if row["role"] == "assistant":
                try:
                    receipt = json.loads(row["content"])
                except ValueError:
                    pass
            if isinstance(receipt, dict) and receipt.get("schema") == _PUBLICATION:
                messages = receipt["messages"]
            else:
                messages = [row]
            for message in messages:
                if message.get("role") not in ("user", "assistant") or not isinstance(message.get("content"), str):
                    raise ValueError("invalid published conversation message")
                history.append({"role": message["role"], "content": message["content"]})
        return history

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

    def run(self, session_id, user_input, *, model="gpt-4.1",
            instructions: str | None = None, cancellation=None):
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
        if any(turn["status"] == "needs_reconciliation" for turn in self.recover(session_id)):
            raise DurableStreamingTurnError("needs_reconciliation")
        request = {"model": model, "stream": True,
                   "input": [*self._history(session_id),
                             {"role": "user", "content": user_input}]}
        if instructions is not None:
            request["instructions"] = instructions
        request = _snapshot(request, self.max_request_chars)
        proposal = _snapshot({"schema": _PROPOSAL, "request": request,
                              "limits": asdict(self.limits)}, self.max_stored_chars)
        turn_id, effect_id, publication_id = (uuid.uuid4().hex for _ in range(3))
        stream, observation, publication = None, None, None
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
            # Even an eager stream implementation cannot send before this commit.
            stage = "stream_unknown"
            stream = StreamingTurn(self.client, request, turn=turn_id, origin=effect_id,
                                   limits=self.limits, clock=self.clock, cancellation=cancellation)
            result = stream.run()
            observation = self._observation(result)
            if result.status != "completed" or result.terminal_status != "completed":
                raise DurableStreamingTurnError("stream_unknown")
            response = next(event["response"] for event in result.raw_evidence
                            if event.get("type") == "response.completed")
            stage = "observation_write_failed"
            self.store.record_observation(turn_id, effect_id, observation)
            # Provider completion is evidence, not admission to conversation
            # history. The adapter owns content validation and presentation;
            # publication must not silently select only part of the answer.
            stage = "invalid_response"
            if any(item.get("type") == "message" and (
                item.get("role") != "assistant" or item.get("status") != "completed"
            ) for item in response["output"]):
                raise ValueError("stream publication requires completed assistant messages")
            stage = "publication_write_failed"
            messages = [{"role": "user", "content": user_input}]
            selected = {}
            for output in result.output_events:
                if output.event.kind == "assistant" and output.event.complete:
                    selected.setdefault(output.output_index, []).append(output.event.text)
            messages.extend({"role": "assistant", "content": "".join(parts)}
                            for parts in selected.values())
            publication = _snapshot({
                "schema": _PUBLICATION, "messages": messages, "responses": [response],
                "output": response["output"], "telemetry": result.telemetry,
                "requested_model": model, "stream": observation, "effect_id": effect_id,
            }, self.max_stored_chars)
            self._publish(turn_id, publication_id, publication, cancellation)
            return DurableStreamingTurnResult(turn_id, effect_id, result, publication)
        except BaseException as error:
            result = stream.result if stream is not None else None
            evidence_write_failed = False
            if stage == "publication_write_failed" and isinstance(error, CancellationRequested):
                stage = "cancelled"
            # Interrupts keep their original type. Best-effort diagnostics never
            # discharge the stable model attempt or authorize later work.
            if result is not None and stage not in ("invalid_response", "publication_write_failed", "cancelled"):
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
