"""Pure Responses request preparation from explicitly assembled context."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from io import StringIO
import inspect
import json
from typing import Literal

from .cancellation import CancellationToken
from .context import ContextItem, Passage, Source
from .messages import MAX_INPUT_BYTES, MAX_MESSAGES, MAX_TEXT_BYTES

_EVIDENCE_TEXT_FIELD = ',"text":'


@dataclass(frozen=True, slots=True)
class RequestProvenance:
    """One occurrence's original range and location in the prepared payload.

    Request offsets are half-open Python character indices in the string at
    request_path. For evidence they cover the entire JSON envelope string.
    """

    item_index: int
    kind: Literal["instruction", "evidence", "message"]
    source: Source
    start: int
    end: int
    request_path: tuple[str | int, ...]
    request_start: int
    request_end: int


@dataclass(frozen=True, slots=True)
class RequestCharacter:
    """One content character in an original occurrence, before request escaping."""

    item_index: int
    kind: Literal["instruction", "evidence", "message"]
    source: Source
    original_offset: int


@dataclass(frozen=True, slots=True)
class PreparedContextRequest:
    """Caller-owned mutable wire payload and immutable local provenance."""

    payload: dict[str, object]
    provenance: tuple[RequestProvenance, ...]

    def trace_position(
        self,
        items: Iterable[ContextItem],
        *,
        scope: str,
        model: str,
        request_path: tuple[str | int, ...],
        position: int,
        max_items: int,
        max_bytes: int,
    ) -> RequestCharacter | None:
        """Validate the whole request and trace a Python character in a payload string.

        Envelope framing, metadata and instruction separators have no origin.
        Invalid selections and mismatched requests raise ValueError.
        """
        _bound("position", position)
        if not _valid_path(request_path):
            raise ValueError("invalid request_path")
        expected = prepare_context_request(
            scope, items, model=model, max_items=max_items, max_bytes=max_bytes,
        )
        if type(self.payload) is not dict or self.payload != expected.payload:
            raise ValueError("request payload differs from original context")
        if (type(self.provenance) is not tuple or self.provenance != expected.provenance
                or not all(_valid_coordinates(entry) for entry in self.provenance)):
            raise ValueError("request provenance differs from original context")

        for entry in expected.provenance:
            if entry.request_path != request_path or position >= entry.request_end:
                continue
            if position < entry.request_start:
                return None
            offset = position - entry.request_start
            if entry.kind == "evidence":
                envelope = expected.payload["input"][request_path[1]]["content"][0]["text"]
                offset = _evidence_offset(envelope, position)
                if offset is None:
                    return None
            return RequestCharacter(entry.item_index, entry.kind, entry.source, entry.start + offset)
        raise ValueError("request_path or position outside prepared text")


def _valid_path(path: tuple[str | int, ...]) -> bool:
    if type(path) is not tuple or len(path) not in (1, 5):
        return False
    if not all(type(part) in (str, int) for part in path):
        return False
    return path == ("instructions",) or (
        len(path) == 5 and type(path[1]) is int and path[1] >= 0
        and path == ("input", path[1], "content", 0, "text")
    )


def _valid_coordinates(entry: RequestProvenance) -> bool:
    """Equality alone would accept booleans or floats in integer fields."""
    return (_valid_path(entry.request_path) and all(type(value) is int for value in (
        entry.item_index, entry.start, entry.end, entry.request_start, entry.request_end,
    )))


def _evidence_offset(envelope: str, position: int) -> int | None:
    """Walk the verified compact JSON text field one original character at a time."""
    cursor = envelope.index(_EVIDENCE_TEXT_FIELD) + len(_EVIDENCE_TEXT_FIELD) + 1
    if position < cursor or position >= len(envelope) - 2:
        return None
    offset = 0
    while cursor < position:
        if envelope[cursor] == "\\":
            cursor += 6 if envelope[cursor + 1] == "u" else 2
        else:
            cursor += 1
        if cursor > position:
            return offset
        offset += 1
    return offset


def _close_iterator(iterator: Iterator[ContextItem]) -> None:
    close = getattr(iterator, "close", None)
    if close is None:
        return
    for candidate in (close, getattr(close, "__call__", None)):
        if (inspect.iscoroutinefunction(candidate)
                or inspect.isgeneratorfunction(candidate)
                or inspect.isasyncgenfunction(candidate)):
            raise TypeError("request iterator cleanup must be synchronous")
    returned = close()
    if (inspect.isawaitable(returned) or inspect.isgenerator(returned)
            or inspect.isasyncgen(returned)):
        # Dispose only an unstarted native coroutine, without executing work or
        # caller finalizers belonging to already suspended deferred objects.
        if (inspect.iscoroutine(returned)
                and inspect.getcoroutinestate(returned) == inspect.CORO_CREATED):
            returned.close()
        raise TypeError("request iterator cleanup must be synchronous") from None


def _bound(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        cancellation.checkpoint()


def _text_chunks(value: str, cancellation: CancellationToken | None) -> Iterator[str]:
    for start in range(0, len(value), 256):
        _checkpoint(cancellation)
        yield value[start:start + 256]
        _checkpoint(cancellation)


def _name(name: str, value: str, cancellation: CancellationToken | None = None) -> None:
    if not isinstance(value, str) or not any(
        any(not char.isspace() for char in chunk)
        for chunk in _text_chunks(value, cancellation)
    ):
        raise ValueError(f"{name} must be a nonempty string")
    _scalar_text(name, value, cancellation)


def _scalar_text(name: str, value: str, cancellation: CancellationToken | None = None) -> None:
    # Reject code units directly: an encoding exception would retain caller text.
    for chunk in _text_chunks(value, cancellation):
        if any("\ud800" <= char <= "\udfff" for char in chunk):
            raise ValueError(f"{name} must contain only Unicode scalar values") from None


def _json_string_chunks(
    value: str, cancellation: CancellationToken | None = None,
) -> Iterator[str]:
    """Yield exactly one ensure_ascii=False JSON string in bounded chunks."""
    _checkpoint(cancellation)
    yield '"'
    # Escaping is character-local, including for supplementary scalar values.
    # Even six-character control escapes and four-byte Python string storage
    # leave ample room below 64 KiB for simultaneously live inner/outer chunks,
    # slices, UTF-8 encodings and the stdlib encoder's temporary storage.
    for chunk in _text_chunks(value, cancellation):
        yield json.dumps(
            chunk, ensure_ascii=False, allow_nan=False,
        )[1:-1]
    _checkpoint(cancellation)
    yield '"'


def _json_string_size(value: str, cancellation: CancellationToken | None = None) -> int:
    return sum(len(chunk.encode("utf-8"))
               for chunk in _json_string_chunks(value, cancellation))


def _utf8_size(value: str, cancellation: CancellationToken | None = None) -> int:
    return sum(len(chunk.encode("utf-8")) for chunk in _text_chunks(value, cancellation))


def _evidence_chunks(
    source: Source, passage: Passage, cancellation: CancellationToken | None = None,
) -> Iterator[str]:
    """Yield the compact envelope without constructing its complete text."""
    yield '{"kind":"evidence","source":{"scope":'
    yield from _json_string_chunks(source.scope, cancellation)
    for name in ("key", "revision", "role"):
        yield f',"{name}":'
        yield from _json_string_chunks(getattr(source, name), cancellation)
    yield '},"start":'
    yield str(passage.start)
    yield ',"end":'
    yield str(passage.end)
    yield _EVIDENCE_TEXT_FIELD
    yield from _json_string_chunks(passage.text, cancellation)
    yield '}'


def _evidence_sizes(
    source: Source, passage: Passage, cancellation: CancellationToken | None = None,
) -> tuple[int, int]:
    """Count both text-part UTF-8 and the outer JSON string, without an envelope."""
    text_bytes, json_bytes = 0, 2  # Outer string quotes.
    for chunk in _evidence_chunks(source, passage, cancellation):
        _checkpoint(cancellation)
        text_bytes += len(chunk.encode("utf-8"))
        json_bytes += _json_string_size(chunk, cancellation) - 2
    return text_bytes, json_bytes


def _evidence_envelope(
    source: Source, passage: Passage, cancellation: CancellationToken | None = None,
) -> str:
    """Materialize only an admitted payload string; escaping scratch stays bounded."""
    with StringIO() as output:
        output.writelines(_evidence_chunks(source, passage, cancellation))
        return output.getvalue()


def _same_json(left: object, right: object) -> bool:
    """Compare retained values without treating booleans as numbers."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(
            _same_json(value, right[key]) for key, value in left.items()
        )
    if type(left) is list:
        return len(left) == len(right) and all(
            _same_json(value, other) for value, other in zip(left, right)
        )
    return left == right


def _validate_stream_publication(row: dict) -> None:
    """Bind the publication attempt and first snapshot to model round zero."""
    effect, marker = row["effects"][0], row["effects"][1]
    effect_id = effect["effect_id"]
    _name("publication effect_id", marker["effect_id"])
    if (marker["status"] != "observed" or marker["effect_id"] == effect_id
            or marker["call_id"] != f'{row["turn_id"]}:publication'
            or marker["tool_call"] != {
                "type": "stream_publication", "name": "stream.publish",
                "call_id": marker["call_id"], "arguments": {"model_effect_id": effect_id},
            } or marker["result"] != {"type": "stream_publication_recorded"}):
        raise ValueError("missing or conflicting stream publication marker")

    proposal, publication = row["request"], row["response"]
    responses = publication["responses"]
    observation = effect["result"]
    raw = observation["raw_evidence"]
    terminals = ("response.completed", "response.incomplete", "response.failed", "response.cancelled", "error")
    if (type(raw) is not list or raw[-1]["type"] != "response.completed"
            or any(raw[index]["type"] in terminals for index in range(len(raw) - 1))
            or not _same_json(raw[-1]["response"], responses[0])):
        raise ValueError("stream terminal response differs from publication")
    if "tools" in proposal["request"]:
        rounds = publication["rounds"]
        if (type(rounds) is not list or len(rounds) != len(responses)
                or not _same_json(rounds[0]["round"], 0)
                or not _same_json(rounds[0]["request"], proposal["request"])):
            raise ValueError("invalid initial stream round")
        initial = rounds[0]
    else:
        if "rounds" in publication or len(responses) != 1:
            raise ValueError("unexpected stream rounds")
        initial = publication
    if initial["effect_id"] != effect_id or not _same_json(initial["stream"], observation):
        raise ValueError("published stream differs from initial observation")


def _submitted_context(row: dict, session_id: str, turn_id: str, max_items: int) -> dict:
    if (type(row["id"]) is not int or row["id"] < 1 or row["status"] != "published"
            or row["session_id"] != session_id or row["turn_id"] != turn_id
            or row["response"]["schema"] != "plaino.session.turn/1"
            or type(row["response"]["responses"]) is not list or type(row["effects"]) is not list):
        raise ValueError("expected a published recovery page row")
    proposal = row["request"]
    context = proposal["context"]
    binding = context["binding"]
    _name("project_scope", binding["project_scope"])
    _bound("authority_revision", binding["authority_revision"])
    if (context["schema"] != "plaino.conversation.submission/1"
            or binding["session_scope"] != session_id):
        raise ValueError("invalid conversation binding")
    origins, provenance = context["origins"], context["provenance"]
    prepared = context["request"]
    if (type(origins) is not list or type(provenance) is not list
            or not 0 < len(origins) == len(provenance) <= max_items
            or type(prepared["input"]) is not list or len(prepared["input"]) > len(origins)
            or set(prepared) != {"model", "instructions", "input"}
            or type(prepared["instructions"]) is not str):
        raise ValueError("invalid or excessive submission items")
    _name("model", prepared["model"])

    first_response = row["response"]["responses"][0]
    _name("response id", first_response["id"])
    effect = row["effects"][0]
    _name("effect_id", effect["effect_id"])
    call, result = effect["tool_call"], effect["result"]
    request = proposal["request"]
    if type(request) is not dict or request.keys() - prepared.keys() - {"stream", "tools"}:
        raise ValueError("invalid initial request")
    if proposal["schema"] == "plaino.streaming.proposal/1":
        operation = "responses.stream"
        if (type(proposal["limits"]) is not dict or request["stream"] is not True
                or call["arguments"]["stream"] is not True
                or result["schema"] != "plaino.streaming.observation/1"
                or result["response_id"] != first_response["id"]
                or result["status"] != "completed" or result["terminal_status"] != "completed"):
            raise ValueError("invalid stream submission")
        _validate_stream_publication(row)
    elif proposal["schema"] == "plaino.session.proposal/1":
        operation = "responses.create"
        if ("stream" in request or result["type"] != "model_response"
                or type(result["response"]) is not dict or not _same_json(result["response"], first_response)):
            raise ValueError("invalid direct submission")
    else:
        raise ValueError("unknown submission schema")
    if (effect["status"] != "observed" or call["type"] != "model_request"
            or effect["call_id"] != f"{turn_id}:model:0" or call["call_id"] != effect["call_id"]
            or call["name"] != operation or not _same_json(call["arguments"], request)
            or any(not _same_json(request[key], value) for key, value in prepared.items())):
        raise ValueError("initial request does not match submission")
    return context


def _validate_submission_layout(context: dict) -> None:
    origins = context["origins"]
    if origins[-1] != "current_input":
        raise ValueError("missing current input")
    groups = ("governing", "selected", "required_effect", "recent", "current_input")
    kinds = ("instruction", "evidence", "evidence", "message", "message")
    inputs = context["request"]["input"]
    project = context["binding"]["project_scope"]
    session = context["binding"]["session_scope"]
    group = input_index = 0
    for index, origin in enumerate(origins):
        group = groups.index(origin, group)
        entry = context["provenance"][index]
        path = entry["request_path"]
        if (type(entry["item_index"]) is not int or entry["item_index"] != index
                or entry["kind"] != kinds[group] or type(path) is not list
                or len(path) not in (1, 5) or not _valid_path(tuple(path))):
            raise ValueError("misaligned submission provenance")
        source = Source(**entry["source"])
        if origin == "governing":
            if path != ["instructions"] or source.scope != project:
                raise ValueError("invalid governing provenance")
            continue
        if (path != ["input", input_index, "content", 0, "text"]
                or (origin == "current_input" and index != len(origins) - 1)):
            raise ValueError("invalid input path")
        if origin == "required_effect" and source.scope not in (project, session):
            raise ValueError("invalid required effect scope")
        if origin in ("recent", "current_input"):
            roles = ("user",) if origin == "current_input" else ("user", "assistant")
            if (source.scope != session or source.role not in roles
                    or inputs[input_index]["role"] != source.role):
                raise ValueError("invalid session message provenance")
        input_index += 1
    if input_index != len(inputs):
        raise ValueError("misaligned submission input")


def _selected_envelope(context: dict, item_index: int) -> str:
    if context["origins"][item_index] != "selected":
        raise ValueError("not a selected occurrence")
    entry = context["provenance"][item_index]
    message = context["request"]["input"][entry["request_path"][1]]
    envelope = message["content"][0]["text"]
    if (type(envelope) is not str
            or message != {"role": "user", "content": [{"type": "input_text", "text": envelope}]}
            or type(entry["request_start"]) is not int or entry["request_start"] != 0
            or type(entry["request_end"]) is not int or entry["request_end"] != len(envelope)):
        raise ValueError("expected a complete evidence text part")
    return envelope


def read_submitted_passage(
    row: dict, *, session_id: str, turn_id: str, item_index: int, max_items: int,
    max_envelope_bytes: int, max_selected_bytes: int,
) -> Passage:
    """Read one historical selection from a published recovery page row."""
    _name("session_id", session_id)
    _name("turn_id", turn_id)
    _bound("item_index", item_index)
    _bound("max_items", max_items)
    _bound("max_envelope_bytes", max_envelope_bytes)
    _bound("max_selected_bytes", max_selected_bytes)
    try:
        context = _submitted_context(row, session_id, turn_id, max_items)
        _validate_submission_layout(context)
        envelope = _selected_envelope(context, item_index)
    except (KeyError, IndexError, TypeError, ValueError, RecursionError):
        raise ValueError("invalid or missing selected submission occurrence") from None
    if len(envelope) > max_envelope_bytes:
        raise ValueError("evidence exceeds max_envelope_bytes")
    _scalar_text("evidence envelope", envelope)
    if _utf8_size(envelope) > max_envelope_bytes:
        raise ValueError("evidence exceeds max_envelope_bytes")
    return _decode_selected_passage(envelope, context["provenance"][item_index], max_selected_bytes)


def _decode_selected_passage(envelope: str, entry: dict, max_selected_bytes: int | None) -> Passage:
    try:
        decoded = json.loads(envelope)
        text = decoded["text"]
        source = Source(**decoded["source"])
        if decoded["source"] != entry["source"]:
            raise ValueError("source differs from provenance")
        passage = Passage(source, entry["start"], entry["end"], text)
        _scalar_text("passage text", text)
    except (KeyError, TypeError, ValueError, RecursionError):
        raise ValueError("invalid selected evidence") from None
    if max_selected_bytes is not None and _utf8_size(text) > max_selected_bytes:
        raise ValueError("passage exceeds max_selected_bytes")
    if _evidence_envelope(source, passage) != envelope:
        raise ValueError("evidence does not match submitted provenance")
    return passage


@dataclass(frozen=True, slots=True)
class SubmittedQuote:
    """One published occurrence, with half-open original character offsets."""

    turn_id: str
    item_index: int
    source: Source
    start: int
    end: int


def _published_contexts(page: dict, session_id: str, max_items: int) -> Iterator[tuple[dict, dict]]:
    if type(page) is not dict or type(page["rows"]) is not list:
        raise ValueError("expected a recovery page")
    previous_id = 0
    turn_ids = set()
    for row in page["rows"]:
        turn_id = row["turn_id"]
        _name("turn_id", turn_id)
        if (row["session_id"] != session_id or turn_id in turn_ids
                or type(row["id"]) is not int or row["id"] <= previous_id):
            raise ValueError("invalid recovery page identity or order")
        previous_id = row["id"]
        turn_ids.add(turn_id)
        if row["status"] in ("proposed", "needs_reconciliation"):
            continue
        proposal = row["request"]
        if row["status"] != "published" or type(proposal) is not dict:
            raise ValueError("invalid recovery row")
        if "context" not in proposal and proposal.get("schema") != "plaino.session.proposal/1":
            continue
        context = _submitted_context(row, session_id, turn_id, max_items)
        _validate_submission_layout(context)
        max_items -= len(context["origins"])
        yield row, context


def find_submitted_quotes(
    page: dict, *, session_id: str, source: Source, position: int, max_items: int,
    max_envelope_bytes: int, max_selected_bytes: int, max_matches: int,
) -> tuple[SubmittedQuote, ...]:
    """Locate selected quotes containing a source character on one recovery page.

    Count all published preparation items, but only matching envelopes and
    passage bytes. No partial results or inference about other pages.
    """
    _name("session_id", session_id)
    if not isinstance(source, Source):
        raise TypeError("source must be a Source")
    for field in ("scope", "key", "revision", "role"):
        _name(f"source {field}", getattr(source, field))
    _bound("position", position)
    _bound("max_items", max_items)
    _bound("max_envelope_bytes", max_envelope_bytes)
    _bound("max_selected_bytes", max_selected_bytes)
    _bound("max_matches", max_matches)

    matches = []
    try:
        for row, context in _published_contexts(page, session_id, max_items):
            for index, origin in enumerate(context["origins"]):
                if origin != "selected":
                    continue
                entry = context["provenance"][index]
                start, end = entry["start"], entry["end"]
                _bound("start", start)
                _bound("end", end)
                if start > end:
                    raise ValueError("invalid selected range")
                if not start <= position < end or Source(**entry["source"]) != source:
                    envelope = _selected_envelope(context, index)
                    _scalar_text("evidence envelope", envelope)
                    _decode_selected_passage(envelope, entry, max_selected_bytes=None)
                    continue
                if len(matches) >= max_matches:
                    raise ValueError("submission exceeds max_matches")
                passage = read_submitted_passage(
                    row, session_id=session_id, turn_id=row["turn_id"], item_index=index,
                    max_items=len(context["origins"]), max_envelope_bytes=max_envelope_bytes,
                    max_selected_bytes=max_selected_bytes,
                )
                max_envelope_bytes -= _utf8_size(_selected_envelope(context, index))
                max_selected_bytes -= _utf8_size(passage.text)
                matches.append(SubmittedQuote(row["turn_id"], index, passage.source, passage.start, passage.end))
    except (KeyError, IndexError, TypeError, RecursionError):
        raise ValueError("invalid recovery page or submission claim") from None
    return tuple(matches)


def _text_message_size(
    role: str, text_json_size: int, cancellation: CancellationToken | None = None,
) -> int:
    return (len('{"role":') + _json_string_size(role, cancellation)
            + len(',"content":[{"type":"input_text","text":')
            + text_json_size + len('}]}'))


def prepare_context_request(
    scope: str,
    items: Iterable[ContextItem],
    *,
    model: str,
    max_items: int,
    max_bytes: int,
    cancellation: CancellationToken | None = None,
) -> PreparedContextRequest:
    """Prepare all supplied context or raise without publishing a partial result.

    Input must retain assemble's instruction/evidence/message group order.
    Only selected evidence may cross scopes. Byte accounting covers the entire
    compact request JSON (ensure_ascii=False, strict UTF-8), not just text.
    The empty request is checked before opening items, and every occurrence is
    checked before requesting another. The messages value layer's safety limits
    also apply. Each acquired iterator's optional synchronous close finishes
    before returning or raising; cleanup failure blocks success or becomes the
    original failure's cause. Callers own selection, reader I/O, currentness,
    authority decisions and submission. Optional cancellation is cooperative at
    item and bounded text-processing checkpoints; it never records a local stop
    or an external outcome observation on the caller's token.
    """
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken or None")
    _checkpoint(cancellation)
    _bound("max_items", max_items)
    _bound("max_bytes", max_bytes)
    _name("scope", scope, cancellation)
    _name("model", model, cancellation)
    if isinstance(items, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise TypeError("items must be an ordered iterable of ContextItem values")

    used_bytes = (len('{"model":') + _json_string_size(model, cancellation)
                  + len(',"instructions":"","input":[]}'))
    if used_bytes > max_bytes:
        raise ValueError("request exceeds max_bytes")
    instructions: list[str] = []
    instruction_chars = 0
    messages: list[dict[str, object]] = []
    input_bytes = 2  # The empty array's brackets are already in used_bytes.
    provenance: list[RequestProvenance] = []
    group_order = {"instruction": 0, "evidence": 1, "message": 2}
    last_group = 0

    # Keep acquisition and cleanup outside a generator boundary so caller
    # StopIteration failures retain their identity instead of PEP 479 wrapping.
    _checkpoint(cancellation)
    iterator = iter(items)
    primary: BaseException | None = None
    try:
        index = 0
        while True:
            _checkpoint(cancellation)
            try:
                item = next(iterator)
            except StopIteration:
                _checkpoint(cancellation)
                break
            _checkpoint(cancellation)
            # Inspect at most one excess occurrence, even for infinite iterators.
            if index >= max_items:
                raise ValueError("request exceeds max_items")
            if not isinstance(item, ContextItem):
                raise TypeError("items must contain ContextItem values")
            if item.kind not in group_order:
                raise ValueError("unknown context kind")
            group = group_order[item.kind]
            if group < last_group:
                raise ValueError("context kind groups must be instruction, evidence, message in order")
            last_group = group
            passage = item.passage
            if not isinstance(passage, Passage):
                raise TypeError("context item must contain a Passage")
            source = passage.source
            for name in ("scope", "key", "revision", "role"):
                _name(f"source {name}", getattr(source, name), cancellation)
            if item.kind != "evidence" and source.scope != scope:
                raise ValueError(f"{item.kind} scope must match the request scope")
            if len(passage.text) > max_bytes:
                raise ValueError("request exceeds max_bytes")
            _scalar_text("passage text", passage.text, cancellation)

            if item.kind == "instruction":
                separator = 2 if instructions else 0
                start = instruction_chars + separator
                instruction_chars = start + len(passage.text)
                # Quotes already belong to the empty instructions string. Each LF
                # in the joining separator becomes two bytes in JSON (backslash+n).
                used_bytes += _json_string_size(passage.text, cancellation) - 2 + 2 * separator
                if used_bytes > max_bytes:
                    raise ValueError("request exceeds max_bytes")
                instructions.append(passage.text)
                path: tuple[str | int, ...] = ("instructions",)
                end = instruction_chars
            else:
                if item.kind == "evidence":
                    role = "user"
                else:
                    if source.role not in ("user", "assistant"):
                        raise ValueError("conversation role must be 'user' or 'assistant'")
                    role = source.role
                if len(messages) >= MAX_MESSAGES:
                    raise ValueError("input exceeds max_messages")
                # This builder only emits one user/assistant text part per message.
                # Enforce the messages layer's public limits before materializing
                # an envelope. Calling its converter here would re-encode whole
                # text strings and allocate scratch proportional to their length.
                if item.kind == "evidence":
                    text_bytes, text_json_size = _evidence_sizes(source, passage, cancellation)
                else:
                    text_bytes = _utf8_size(passage.text, cancellation)
                    text_json_size = _json_string_size(passage.text, cancellation)
                if text_bytes > MAX_TEXT_BYTES:
                    raise ValueError(f"text exceeds {MAX_TEXT_BYTES} UTF-8 bytes")
                contribution = (_text_message_size(role, text_json_size, cancellation)
                                + int(bool(messages)))
                input_bytes += contribution
                if input_bytes > MAX_INPUT_BYTES:
                    raise ValueError("input exceeds max_bytes")
                used_bytes += contribution
                if used_bytes > max_bytes:
                    raise ValueError("request exceeds max_bytes")
                text = (_evidence_envelope(source, passage, cancellation) if item.kind == "evidence"
                        else passage.text)
                message = {"role": role, "content": [{"type": "input_text", "text": text}]}
                path = ("input", len(messages), "content", 0, "text")
                start, end = 0, len(text)
                messages.append(message)

            provenance.append(RequestProvenance(
                index, item.kind, source, passage.start, passage.end, path, start, end,
            ))
            index += 1
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            _close_iterator(iterator)
        except BaseException as cleanup_error:
            if primary is not None:
                raise primary from cleanup_error
            raise

    _checkpoint(cancellation)
    payload: dict[str, object] = {
        "model": model,
        "instructions": "\n\n".join(instructions),
        "input": messages,
    }
    prepared = PreparedContextRequest(payload, tuple(provenance))
    _checkpoint(cancellation)
    return prepared
