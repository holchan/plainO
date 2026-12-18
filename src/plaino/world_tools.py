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

from plaino.cancellation import CancellationToken
from plaino.grant_store import GrantConflict, GrantStore
from plaino.session import ToolObservations, TurnStore
from plaino.tool_permissions import PermissionProposal, authorize
from plaino.tools import ToolRegistry, _json_value, _signature_target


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


@dataclass(frozen=True)
class GrantSelection:
    """Host-selected grant revision, never taken from model arguments."""

    grant_id: str
    revision: int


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
                captured = WorldTool(tool.name, tool.description, _capture(tool.parameters),
                                     tool.effect, tool.binding, tool.preflight, tool.execute)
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
        self._registry = ToolRegistry(observe=observations)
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
                or output.count(attempt["data"]) != 1):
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
        if type(arguments) is not dict:
            raise ValueError("arguments must be an object")
        scope = _capture({"schema": "plaino.world.scope/1", "name": name,
                          "binding": tool.binding, "parameters": tool.parameters,
                          "effect": tool.effect, "arguments": arguments})
        encoded = json.dumps(scope, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        digest = hashlib.sha256(encoded.encode("ascii")).hexdigest()
        return PermissionProposal(self.session_id, f"{name}@sha256:{digest}", tool.effect)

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
        finally:
            self._context = None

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
            return tool.execute(**deepcopy(arguments))
        except WorldPreconditionError as error:
            # Only the provider can establish that its final native check refused
            # before a consequence. Preserve that fact as a settled refusal.
            return _refusal(error.code)

    @staticmethod
    def _preflight(tool, arguments):
        returned = tool.preflight(**deepcopy(arguments))
        if returned is not None:
            if inspect.iscoroutine(returned):
                returned.close()
            raise TypeError("preflight must complete synchronously and return None")
