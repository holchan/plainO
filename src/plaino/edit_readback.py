"""Compare a direct turn's pending edit with its journaled native preview."""

from dataclasses import asdict, dataclass, replace

from .context import ContextItem, Passage, Source
from .context_request import prepare_context_request
from .conversation_context import ConversationBinding
from .patch_tools import LocalPatchProvider, _ordered_edits, _patch_settled
from .recovery import _same_json, _text, inspect_pending_dispatch
from .session import TurnError, _preflight_calls, _reported_usage, _validate_messages
from .store import TurnStore, _stored_json


@dataclass(frozen=True, slots=True)
class EditReadback:
    """Journal identities and a fresh observation, not a settlement."""

    session_id: str
    turn_id: str
    turn_position: int
    preview_effect_id: str
    preview_call_id: str
    effect_id: str
    call_id: str
    operation_id: str
    comparison: dict


def _prepared(context: dict, session: str, initial: dict, max_bytes: int) -> None:
    """Rebuild wire framing from the recorded occurrences, not today's authority."""
    binding = ConversationBinding(**context["binding"])
    origins, entries = context["origins"], context["provenance"]
    captured = context["request"]
    if (set(context) != {"schema", "binding", "request", "origins", "provenance"}
            or context["schema"] != "plaino.conversation.submission/1" or binding.session_scope != session
            or type(origins) is not list or type(entries) is not list or not 0 < len(origins) == len(entries) <= 4096
            or origins[-1] != "current_input" or origins.count("current_input") != 1
            or origins.count("governing") > binding.authority_revision
            or (binding.authority_revision == 1 and "governing" not in origins)
            or set(captured) != {"model", "instructions", "input"}
            or not _same_json(captured, {key: initial[key] for key in captured})):
        raise ValueError("invalid prepared submission")
    groups = ("governing", "selected", "required_effect", "recent", "current_input")
    items, sources = [], []
    group = index = offset = 0
    for origin, entry in zip(origins, entries):
        group = groups.index(origin, group)
        source = Source(**entry["source"])
        sources.append(source)
        if origin == "governing":
            text = captured["instructions"][offset:entry["request_end"]]
            if source.scope != binding.project_scope or entry["request_start"] != offset or not text.strip():
                raise ValueError("invalid governing source")
            offset += len(text) + 2
            source = replace(source, scope=session)
        else:
            text = captured["input"][index]["content"][0]["text"]
            index += 1
            if origin == "required_effect" and source.scope not in (session, binding.project_scope):
                raise ValueError("foreign required effect")
            if origin in ("selected", "required_effect"):
                text = _stored_json(text)["text"]
        kind = ("instruction", "evidence", "evidence", "message", "message")[group]
        items.append(ContextItem(kind, Passage(source, entry["start"], entry["end"], text)))
    if any(item == items[-1] for item in items[:-1]):
        raise ValueError("repeated current input")
    rebuilt = prepare_context_request(session, items, model=initial["model"], max_items=4096, max_bytes=max_bytes)
    provenance = [dict(asdict(entry), source=asdict(source), request_path=list(entry.request_path))
                  for entry, source in zip(rebuilt.provenance, sources, strict=True)]
    if not _same_json(rebuilt.payload, captured) or not _same_json(provenance, entries):
        raise ValueError("misaligned prepared context")


def _initial(row: dict, max_bytes: int) -> dict:
    proposal = row["request"]
    prepared = proposal.get("schema") == "plaino.session.proposal/1"
    initial = proposal["request"] if prepared else proposal
    messages = initial["input"]
    if (type(initial) is not dict or initial.keys() - {"model", "input", "instructions", "tools"}
            or type(initial["model"]) is not str or not initial["model"].strip()
            or type(initial.get("instructions", "")) is not str or type(initial.get("tools", [])) is not list
            or any(type(tool) is not dict for tool in initial.get("tools", []))
            or type(messages) is not list or not messages or messages[-1]["role"] != "user"):
        raise ValueError("invalid direct request")
    if prepared:
        if set(proposal) != {"schema", "request", "context"}:
            raise ValueError("invalid submission envelope")
        _prepared(proposal["context"], row["session_id"], initial, max_bytes)
    elif any(set(message) != {"role", "content"} or message["role"] not in ("user", "assistant")
             or type(message["content"]) is not str for message in messages):
        raise ValueError("invalid direct history")
    return initial


def _proposals(response: dict, proposed: set[str]) -> list[dict]:
    output = response["output"]
    if any(type(item) is not dict or item.get("type") == "custom_tool_call" for item in output):
        raise ValueError("invalid model output")
    _reported_usage(response, include_usage_details=False)
    _validate_messages(output)
    calls = [item for item in output if item.get("type") == "function_call"]
    _preflight_calls(calls, proposed)
    proposed.update(item["call_id"] for item in calls)
    if not calls:
        raise ValueError("missing function proposal")
    return calls


def _check_edit(call: dict, output: dict, selected_request: dict, selected_preview: dict) -> None:
    selected = selected_request["operation_id"]
    saved = _stored_json(output["output"])
    error = saved.get("error")
    refusal = (set(saved) == {"error"} and type(error) is dict and not error.keys() - {"code", "message"}
               and error.get("code") == "invalid_arguments" and type(error.get("message", "")) is str)
    if call["name"] == "readback_edit":
        if not refusal and not (set(saved) == {"error"} and error["code"] == "unknown_tool"):
            _check_lookup(_stored_json(call["arguments"]), saved, selected)
        return
    try:
        request = _stored_json(call["arguments"])
        fields = {"operation_id", "path", "identity", "revision"}
        if request.keys() != fields | {"edits"} or any(type(request[key]) is not str for key in fields):
            raise ValueError("invalid edit arguments")
        _ordered_edits(request["edits"])
    except ValueError:
        if refusal:
            return
        raise
    identity = request["operation_id"]
    if (call["name"] == "preview_edit" and saved.get("status") == "preview"
            and _same_json(request, selected_request) and _same_json(saved, selected_preview)):
        return
    if (identity == selected or saved.get("operation_id", identity) != identity
            or not refusal and call["name"] == "apply_edit" and not _patch_settled(call, output)
            or not refusal and saved.get("status") != "rejected" and "operation_id" not in saved):
        raise ValueError("conflicting edit")


def _check_lookup(request: dict, saved: dict, selected: str) -> None:
    lookup = request["operation_id"]
    if (set(request) != {"operation_id"} or type(lookup) is not str
            or saved.get("operation_id", lookup) != lookup):
        raise ValueError("conflicting lookup identity")
    if saved.get("status") == "rejected" and saved["error"]["code"] == "operation_unknown":
        if (saved.get("requires_readback", False) is not False or saved.get("applied_edits", []) != []
                or saved.keys() & {"attempt", "observed_state", "source", "observed_source", "observed_revision",
                                   "old_revision", "new_revision"}):
            raise ValueError("contradictory negative lookup")
        return
    if (lookup == selected or (saved.get("status") == "readback" and "operation_id" not in saved)
            or ("attempt" in saved and saved["attempt"]["operation_id"] != saved["operation_id"])):
        raise ValueError("conflicting readback")


def _validate_rounds(row: dict, request: dict, preview: dict, selected_calls: set[str], max_bytes: int) -> None:
    """Follow direct model rounds and their ordered dispatches up to the crash."""
    operation_id = request["operation_id"]
    expected = initial = _initial(row, max_bytes)
    responses, proposed = set(), set()
    effects = iter(row["effects"])
    for model in effects:
        call, result = model["tool_call"], model["result"]
        if (call["type"] != "model_request" or call["name"] != "responses.create"
                or call["call_id"] != f'{row["turn_id"]}:model:{len(responses)}'
                or not _same_json(call["arguments"], expected) or model["status"] != "observed"
                or result["type"] != "model_response"):
            raise ValueError("missing direct model round")
        response = result["response"]
        if (response["status"] != "completed" or response.get("error") is not None
                or ("previous_response_id" in response
                    and response["previous_response_id"] != expected.get("previous_response_id"))
                or type(response["id"]) is not str or not response["id"].strip()
                or response["id"] in responses or type(response["output"]) is not list):
            raise ValueError("invalid model response")
        responses.add(response["id"])
        outputs = []
        calls = iter(_proposals(response, proposed))
        for proposal in calls:
            effect = next(effects, None)
            if effect is None or not _same_json(proposal, effect["tool_call"]):
                raise ValueError("unmatched proposal")
            if effect["status"] == "unknown":
                if effect is not row["effects"][-1]:
                    raise ValueError("unexpected pending dispatch")
                if any(call["name"] in ("preview_edit", "apply_edit") and
                       _stored_json(call["arguments"]).get("operation_id") == operation_id for call in calls):
                    raise ValueError("ambiguous edit operation")
                return
            output = effect["result"]
            if (output["type"] != "function_call_output" or output.get("status", "completed") != "completed"
                    or output["call_id"] != proposal["call_id"]
                    or type(output["output"]) is not str):
                raise ValueError("uncorrelated tool output")
            if (proposal["name"] in ("preview_edit", "apply_edit", "readback_edit")
                    and proposal["call_id"] not in selected_calls):
                _check_edit(proposal, output, request, preview)
            outputs.append(output)
        expected = {key: initial[key] for key in ("model", "tools", "instructions") if key in initial}
        expected.update(previous_response_id=response["id"], input=outputs)
    raise ValueError("missing pending dispatch")


def compare_pending_edit(
    store: TurnStore, provider: LocalPatchProvider, *, session_id: str, turn_id: str,
    turn_position: int, preview_effect_id: str, effect_id: str, max_effects: int, max_bytes: int,
) -> EditReadback:
    """Inspect once under caller-exclusive session use, without replay or settlement."""
    if type(turn_position) is not int or turn_position < 1:
        raise ValueError("turn_position must be a positive integer")
    for identity in (session_id, turn_id, preview_effect_id, effect_id):
        _text(identity, name="journal identity")
    page = store.recovery_page(session_id, limit=1, after_id=turn_position - 1,
                               upper_id=turn_position, max_effects=max_effects, max_bytes=max_bytes)
    try:
        row, = page["rows"]
        pending = inspect_pending_dispatch(row, session_id=session_id, turn_id=turn_id,
                                           effect_id=effect_id, max_effects=max_effects)
        if (row["id"] != turn_position or row["effects"][-1]["effect_id"] != effect_id
                or pending.diagnostic is not None or pending.tool_call["name"] != "apply_edit"):
            raise ValueError("expected pending direct apply")
        observed, = [effect for effect in row["effects"] if effect["effect_id"] == preview_effect_id]
        call = observed["tool_call"]
        request = _stored_json(pending.tool_call["arguments"])
        if (observed["status"] != "observed" or call["type"] != "function_call" or call["name"] != "preview_edit"
                or call["call_id"] == pending.call_id or not _same_json(request, _stored_json(call["arguments"]))):
            raise ValueError("expected matching preview")
        preview = _stored_json(observed["result"]["output"])
        _validate_rounds(row, request, preview, {call["call_id"], pending.call_id}, max_bytes)
    except (KeyError, IndexError, TypeError, ValueError, RecursionError, TurnError):
        raise ValueError("expected a matching direct preview and pending edit") from None
    comparison = provider.compare_edit(request, preview)
    if comparison["status"] == "rejected":
        raise ValueError("invalid or unsupported retained edit plan")
    return EditReadback(session_id, turn_id, turn_position, preview_effect_id, call["call_id"],
                        effect_id, pending.call_id, request["operation_id"], comparison)
