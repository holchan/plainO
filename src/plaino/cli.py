"""Direct terminal chat. Importing this module does not start a session or I/O."""

import argparse
import codecs
from contextlib import ExitStack, closing
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
from urllib.parse import urlsplit


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # ArgumentParser includes supplied values in several diagnostics.  A
        # value can be a credential, so retain the option and a useful error
        # category while never echoing the offending token.
        if message.startswith("unrecognized arguments:"):
            message = "unrecognized arguments; use --help for supported options"
        elif message.startswith("argument "):
            option = message.split(":", 1)[0]
            names = option.removeprefix("argument ").split("/")
            if not all(name in self._option_string_actions for name in names):
                option = "argument"
            if "expected one argument" in message:
                detail = "expected one argument"
            elif "ignored explicit argument" in message:
                detail = "explicit value is not accepted"
            else:
                detail = "invalid value"
            message = f"{option}: {detail}"
        else:
            message = "invalid arguments; use --help for supported options"
        super().error(message)


def _timeout(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("timeout must be a positive number") from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("timeout must be finite and positive")
    return seconds


def _positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _evidence_range(value: str) -> tuple[str, int, int]:
    parts = value.rsplit(":", 2)
    if (len(parts) != 3 or not parts[0]
            or any(re.fullmatch(r"[0-9]+", offset) is None for offset in parts[1:])):
        raise argparse.ArgumentTypeError("use PATH:START:END with character offsets")
    start, end = map(int, parts[1:])
    if start > end:
        raise argparse.ArgumentTypeError("start must not exceed end")
    return parts[0], start, end


def _evidence_scope(value: str) -> str:
    if (not value.strip() or len(value) > 4096
            or len(value.encode("utf-8", errors="strict")) > 4096):
        raise argparse.ArgumentTypeError("scope must contain 1 to 4096 UTF-8 bytes")
    return value


def _archive_selection(value: str) -> dict:
    """Admit a small exact pin without opening the archive or echoing input."""
    def unique(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError
            result[key] = item
        return result

    try:
        if len(value) > 4096 or len(value.encode("utf-8", errors="strict")) > 4096:
            raise ValueError
        selection = json.loads(value, object_pairs_hook=unique)
        if not isinstance(selection, dict) or set(selection) != {
            "scope", "key", "revision", "role", "start", "end",
        }:
            raise ValueError
        for name in ("scope", "key", "revision", "role"):
            text = selection[name]
            if not isinstance(text, str) or not text.strip():
                raise ValueError
            text.encode("utf-8", errors="strict")
        if (type(selection["start"]) is not int or type(selection["end"]) is not int
                or not 0 <= selection["start"] <= selection["end"]):
            raise ValueError
        return selection
    except (ValueError, RecursionError):
        raise argparse.ArgumentTypeError("use bounded JSON with scope, key, revision, role, start and end") from None


def _base_url(value: str) -> str:
    try:
        url = urlsplit(value)
        valid = (
            url.scheme in ("http", "https") and url.hostname and url.port != 0
            and not url.username and not url.password and not url.query and not url.fragment
            and not any(char.isspace() or ord(char) < 32 for char in value)
        )
    except ValueError:
        valid = False
    if not valid:
        raise argparse.ArgumentTypeError(
            "base URL must be HTTP(S), without credentials, query or fragment"
        )
    return value


def _parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        description="Send one prompt, or chat one line at a time until EOF.",
        allow_abbrev=False,
    )
    parser.add_argument("prompt", nargs="?", help="one prompt; omit for interactive or piped lines")
    parser.add_argument("--model", help="explicit provider model name (required for chat)")
    parser.add_argument("--base-url", type=_base_url, help="API base URL (required for chat, before /responses)")
    parser.add_argument("--timeout", type=_timeout, default=60.0, metavar="SECONDS")
    parser.add_argument("--max-prompt-bytes", type=_positive_integer, default=1048576,
                        metavar="BYTES", help="positive UTF-8 byte limit per new prompt (default: 1048576)")
    parser.add_argument("--stream", action="store_true",
                        help="opt in to bounded streaming assistant text previews")
    parser.add_argument("--durable-stream", action="store_true",
                        help="retain bounded stream evidence and recovery fences; requires --state")
    parser.add_argument("--governing-state", metavar="FILE",
                        help="persisted GoverningStore; requires --project-scope and --durable-stream")
    parser.add_argument("--project-scope", metavar="ID", help="project authority bound to this session")
    parser.add_argument("--evidence", action="append", type=_evidence_range, default=[],
                        metavar="PATH:START:END", help="explicit root-relative UTF-8 character range; repeat up to 64 times")
    parser.add_argument("--evidence-root", metavar="DIR", help="allowed root for selected file evidence; requires governed durable chat")
    parser.add_argument("--evidence-archive", metavar="FILE",
                        help="existing EvidenceStore for explicitly pinned originals; requires governed durable chat")
    parser.add_argument("--evidence-scope", action="append", type=_evidence_scope, default=[], metavar="ID",
                        help="allow one archive scope; repeat up to 64 times")
    parser.add_argument("--archive-evidence", action="append", type=_archive_selection, default=[], metavar="JSON",
                        help="exact scope/key/revision/role/start/end selection (4096 UTF-8 bytes); at most 64 file and archive ranges combined")
    parser.add_argument("--max-evidence-bytes", type=_positive_integer, metavar="BYTES",
                        help="aggregate selected UTF-8 byte allowance per prompt (default: 65536)")
    parser.add_argument("--max-evidence-source-bytes", type=_positive_integer, metavar="BYTES",
                        help="whole-file byte limit per evidence source (default: 1048576)")
    parser.add_argument("--reconcile-turn", metavar="ID", help="explicitly reconcile one durable streamed turn")
    parser.add_argument("--reconciliation", metavar="FILE", help="identified readback and authority JSON")
    parser.add_argument("--instructions", metavar="TEXT",
                        help="current instructions for every prompt in this process (not conversation history)")
    credentials = parser.add_mutually_exclusive_group()
    credentials.add_argument("--api-key-env", default="OPENAI_API_KEY", metavar="NAME",
                             help="environment variable containing the credential (default: OPENAI_API_KEY)")
    credentials.add_argument("--anonymous", action="store_true",
                             help="explicitly send without credentials to the configured endpoint; no key lookup")
    parser.add_argument("--state", metavar="FILE", help="optional local TurnStore database")
    saved_actions = parser.add_mutually_exclusive_group()
    saved_actions.add_argument("--state-status", action="store_true",
                               help="inspect saved recovery IDs and statuses without sending work; requires --state")
    saved_actions.add_argument("--list-sessions", action="store_true",
                               help="list saved session IDs without bodies; requires --state")
    saved_actions.add_argument("--export-transcript", metavar="FILE",
                               help="export original evidence for --session-id as JSONL; requires --state")
    parser.add_argument("--max-sessions", type=_positive_integer, metavar="COUNT",
                        help="session inventory limit (default: 1000); requires --list-sessions")
    parser.add_argument("--max-session-metadata-bytes", type=_positive_integer, metavar="BYTES",
                        help="total UTF-8 session ID limit (default: 65536); requires --list-sessions")
    parser.add_argument("--max-export-records", type=_positive_integer, metavar="COUNT",
                        help="transcript record limit (default: 100000); requires --export-transcript")
    parser.add_argument("--max-export-bytes", type=_positive_integer, metavar="BYTES",
                        help="total transcript byte limit (default: 67108864); requires --export-transcript")
    parser.add_argument("--max-export-record-bytes", type=_positive_integer, metavar="BYTES",
                        help="JSONL line byte limit (default: 1048576); requires --export-transcript")
    parser.add_argument("--session-id", default="chat", metavar="ID",
                        help="conversation identity (default: chat); reuse with --state to continue")
    return parser


class _PromptTooLarge(ValueError):
    """New input exceeded CLI admission, before any turn was proposed."""


def _input_characters():
    """Acquire one scalar without text-wrapper or binary-buffer prefetch."""
    binary = getattr(sys.stdin, "buffer", None)
    if binary is None:
        # Embedders and text-only test streams already supply decoded scalars.
        while part := sys.stdin.readline(1):
            yield part
        return
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    while True:
        # BufferedReader.read(1) can refill its whole buffer. read1(1) instead
        # requests at most one byte from the underlying stream, including pipes.
        byte = binary.read1(1)
        part = decoder.decode(byte, final=not byte)
        if part:
            yield part
        if not byte:
            return


def _prompt_line(max_bytes: int) -> str:
    """Read one finite line, allowing two framing bytes and one scalar lookahead.

    UTF-8 uses at most four bytes per scalar. Check each scalar before acquiring
    another so established overflow cannot trigger further reading or decoding.
    Never drain a rejected line, even if it is all whitespace.
    """
    parts = []
    byte_count = trailing_endings = 0
    for part in _input_characters():
        byte_count += len(part.encode("utf-8", errors="strict"))
        parts.append(part)
        content = part.rstrip("\r\n")
        if content:
            trailing_endings = len(part) - len(content)
        else:
            trailing_endings += len(part)
        if byte_count - trailing_endings > max_bytes or byte_count > max_bytes + 2:
            raise _PromptTooLarge
        if part.endswith("\n"):
            return "".join(parts)
    return "".join(parts)


def _prompts(prompt: str | None, max_bytes: int):
    if prompt is not None:
        if len(prompt.encode("utf-8", errors="strict")) > max_bytes:
            raise _PromptTooLarge
        if not prompt.strip():
            raise ValueError("prompt must not be blank")
        yield prompt
        return
    while True:
        if sys.stdin.isatty():
            print("You> ", end="", file=sys.stderr, flush=True)
        line = _prompt_line(max_bytes)
        if not line:
            return
        text = line.rstrip("\r\n")
        if text.strip():
            yield text


def _configure_stdio() -> None:
    """Make redirected terminal text consistently UTF-8 on every platform.

    Windows otherwise chooses the active console/code-page encoding for pipes.
    Reconfiguring the standard wrappers keeps provider payloads and replies
    lossless while retaining strict decoding so malformed input is reported.
    Test doubles and embedders may expose StringIO-like streams without
    ``reconfigure``; those streams already provide decoded text.
    """
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="strict")


def _redact(value, secret: str | None):
    """Keep an echoed transport credential out of runner-owned evidence too."""
    if secret is None:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[redacted]")
    if isinstance(value, list):
        return [_redact(item, secret) for item in value]
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            name = _redact(key, secret)
            if name in redacted:
                # Neither member is authoritative. Keep names and values out of
                # the failure, including a caught provider's displayed context.
                raise ValueError("credential redaction would merge JSON members") from None
            redacted[name] = _redact(item, secret)
        return redacted
    return value


def _redact_assistant_fragments(value, secret: str):
    """Sanitize the same assembled text that display consumes, before storage.

    Replace only matching spans, keeping message/content types and unrelated
    text in their original blocks. The caller owns this detached observation.
    """
    if isinstance(value, list):
        for item in value:
            _redact_assistant_fragments(item, secret)
        return
    if not isinstance(value, dict):
        return
    output = value.get("output")
    if isinstance(output, list):
        fields = []
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                field = {"output_text": "text", "refusal": "refusal"}.get(part.get("type"))
                if field is not None and isinstance(part.get(field), str):
                    fields.append((part, field))
        joined = "".join(part[field] for part, field in fields)
        matches = list(re.finditer(re.escape(secret), joined))
        start = 0
        for part, field in fields:
            text = part[field]
            end = start + len(text)
            cursor = start
            pieces = []
            for match in matches:
                if match.end() <= start:
                    continue
                if match.start() >= end:
                    break
                pieces.append(text[cursor - start:max(start, match.start()) - start])
                if match.start() >= start:
                    pieces.append("[redacted]")
                cursor = min(end, match.end())
            pieces.append(text[cursor - start:])
            part[field] = "".join(pieces)
            start = end
    for child in value.values():
        _redact_assistant_fragments(child, secret)


def _safe_redact(value, secret: str | None):
    detached = deepcopy(value)
    if secret is not None:
        _redact_assistant_fragments(detached, secret)
    return _redact(detached, secret)


class _ReplyClient:
    """Observe the last atomic response without depending on a runner result type.

    The runner owns progression and publication. This presentation boundary only
    captures create's agreed response envelope after credential redaction.
    Provider failures retain their category and redacted structured evidence.
    """

    def __init__(self, client, secret: str | None):
        self.client = client
        self.secret = secret
        self.response = None

    def create(self, payload: dict) -> dict:
        self.response = None
        # Authentication belongs in the transport, never a recorded request.
        if _redact(payload, self.secret) != payload:
            raise ValueError("credential found in model input")
        try:
            response = self.client.create(payload)
        except Exception as error:
            # TurnRunner records provider-declared failures from .response.
            # Redact before that evidence crosses into runner-owned storage,
            # while preserving the exception type and the failed outcome.
            replacements = {}
            for field in ("response", "event"):
                evidence = getattr(error, field, None)
                if isinstance(evidence, dict):
                    replacements[field] = _safe_redact(evidence, self.secret)
            # Admit all evidence before replacing any caller-owned fields.
            for field, evidence in replacements.items():
                setattr(error, field, evidence)
            raise
        self.response = _safe_redact(response, self.secret)
        return self.response


class _IncompleteStream(Exception):
    """Validated provider stop, retained as observation rather than completion."""

    def __init__(self, response):
        self.response = response
        super().__init__("streamed response is incomplete")


class _StreamingReplyClient(_ReplyClient):
    """Adapt one bounded streamed turn to the runner's create boundary.

    The generator resumes after yield only when StreamingTurn accepted the
    event. Closing on rejection skips presentation of that event. This keeps
    validation and limits in the composition instead of duplicating them here.
    """

    def __init__(self, client, secret, compose):
        super().__init__(client, secret)
        self.compose = compose
        self.pending = ""
        self.preview_received = False

    def _text(self, text):
        if self.secret is None:
            return text
        text = (self.pending + text).replace(self.secret, "[redacted]")
        # Retain only a suffix which could become the credential on the next
        # delta. Ordinary text is flushed immediately, even on a slow stream.
        count = min(len(text), len(self.secret) - 1)
        while count and not self.secret.startswith(text[-count:]):
            count -= 1
        self.pending = text[-count:] if count else ""
        return text[:-count] if count else text

    def stream(self, payload):
        events = self.client.stream(payload)
        try:
            for event in events:
                # Charge original evidence before copying or shortening it for
                # presentation. Rejection closes this generator at the yield.
                yield event
                if event["type"] in ("response.output_text.delta", "response.refusal.delta"):
                    if event["delta"]:
                        self.preview_received = True
                    print(self._text(event["delta"]), end="", flush=True)
        finally:
            events.close()

    def create(self, payload):
        self.response = None
        self.pending = ""
        self.preview_received = False
        if _redact(payload, self.secret) != payload:
            raise ValueError("credential found in model input")
        result = self.compose(self, payload).run()
        if (result.status not in ("completed", "incomplete")
                or result.terminal_status != result.status):
            raise ValueError("stream failed before a validated terminal response")
        # The accepted terminal is the last admitted event. Only its sanitized
        # snapshot crosses into runner-owned observation and publication.
        self.response = _safe_redact(result.raw_evidence[-1]["response"], self.secret)
        if self.pending:
            print(self.pending, end="", flush=True)
            self.pending = ""
        if result.status == "incomplete":
            # TurnRunner records exceptions' response evidence, then propagates
            # the failure. It must not publish an incomplete snapshot as complete.
            raise _IncompleteStream(self.response)
        return self.response


def _reply_text(response, *, allow_empty=False) -> str:
    if not isinstance(response, dict) or response.get("status") != "completed":
        raise ValueError("turn did not produce a completed response")
    output = response.get("output")
    if not isinstance(output, list) or any(
        isinstance(item, dict) and item.get("type") in ("function_call", "custom_tool_call")
        for item in output
    ):
        raise ValueError("turn did not finish tool progression")
    parts = []
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
            continue
        if item.get("status", "completed") != "completed" or not isinstance(item.get("content"), list):
            raise ValueError("assistant message is incomplete")
        for part in item["content"]:
            if not isinstance(part, dict):
                raise ValueError("invalid assistant content")
            field = {"output_text": "text", "refusal": "refusal"}.get(part.get("type"))
            if field is not None:
                if not isinstance(part.get(field), str):
                    raise ValueError("invalid assistant text")
                parts.append(part[field])
    if not parts and not allow_empty:
        raise ValueError("response contains no assistant text")
    return "".join(parts)


def _components(state: bool):
    # Lazy imports keep --help, EOF, and module imports independent of providers.
    from plaino.responses import ResponsesClient
    from plaino.session import TurnRunner
    from plaino.tools import ToolRegistry

    if state:
        from plaino.store import TurnStore
    else:
        TurnStore = None
    return ResponsesClient, ToolRegistry, TurnRunner, TurnStore


def _streaming_component():
    from plaino.streaming_turn import StreamingTurn
    return StreamingTurn


class _DurableReplyClient(_StreamingReplyClient):
    """Redact admitted stream evidence before the durable runner retains it."""

    def __init__(self, client, secret):
        super().__init__(client, secret, None)

    def stream(self, payload):
        from plaino.event_output import EventOutputLimits, ResponsesEventAdapter
        from plaino.responses import ResponsesProviderError
        from plaino.streaming_turn import StreamingTurnLimits

        if _redact(payload, self.secret) != payload:
            raise ValueError("credential found in model input")
        limits = StreamingTurnLimits()
        # Charge original evidence before redaction can shorten it. The durable
        # runner independently validates the sanitized events it actually owns.
        event_limits = EventOutputLimits(
            max_events=limits.max_events, max_event_chars=limits.max_event_chars,
            max_total_chars=limits.max_raw_evidence_chars,
            max_depth=limits.max_depth, max_nodes=limits.max_nodes,
        )
        adapter = None
        identity = None
        originals = []
        output_count = output_chars = 0

        def admit(event):
            nonlocal adapter, identity, output_count, output_chars
            response = event.get("response")
            discovered = (response.get("id") if isinstance(response, dict) else None) or event.get("response_id")
            if adapter is None or (identity is None and discovered is not None):
                identity = discovered
                adapter = ResponsesEventAdapter(identity or "response", limits=event_limits)
                for original in originals:
                    adapter.feed(original)
            outputs = adapter.feed(event)
            originals.append(event)
            output_count += len(outputs)
            output_chars += sum(len(item.event.text or "") for item in outputs)
            if output_count > limits.max_output_events or output_chars > limits.max_output_chars:
                raise ValueError("original stream exceeds output budget")

        self.pending = ""
        self.preview_received = False
        events = self.client.stream(payload)
        try:
            for event in events:
                admit(event)
                safe = _safe_redact(event, self.secret)
                if event["type"] == "response.completed":
                    # This CLI has no tool continuation owner. Reject unfinished
                    # proposals before the runner can publish a successful turn.
                    _reply_text(safe["response"], allow_empty=True)
                delta = event["type"] in ("response.output_text.delta", "response.refusal.delta")
                if delta:
                    safe["delta"] = self._text(event["delta"])
                yield safe
                # Resuming establishes that the durable composition admitted it.
                if delta:
                    self.preview_received |= bool(event["delta"])
                    print(safe["delta"], end="", flush=True)
        except ResponsesProviderError as error:
            # The transport raises rather than yields failed/cancelled/error
            # events. Charge that original event too, then sanitize all fields
            # atomically before StreamingTurn can retain exception evidence.
            if isinstance(error.event, dict):
                admit(error.event)
            replacements = {
                field: _safe_redact(getattr(error, field), self.secret)
                for field in ("response", "event") if isinstance(getattr(error, field), dict)
            }
            for field, evidence in replacements.items():
                setattr(error, field, evidence)
            raise
        finally:
            events.close()


def _bind_project(path, session_id, governing_path, project_scope):
    """CLI-owned immutable binding, separate from governing decisions/history."""
    desired = ((str(Path(governing_path).resolve()), project_scope)
               if governing_path is not None else None)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        exists = connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='plaino_cli_bindings'"
        ).fetchone()
        row = connection.execute(
            "SELECT governing_path, project_scope FROM plaino_cli_bindings WHERE session_id=?",
            (session_id,),
        ).fetchone() if exists else None
        if row is not None and row != desired:
            raise ValueError("session binding differs; use the original project configuration")
        if desired is not None and row is None:
            # Do not reinterpret an existing unbound conversation as governed.
            if connection.execute("SELECT 1 FROM turns WHERE session_id=?", (session_id,)).fetchone():
                raise ValueError("choose a new session ID for this project binding")
            connection.execute("""CREATE TABLE IF NOT EXISTS plaino_cli_bindings (
                session_id TEXT PRIMARY KEY, governing_path TEXT NOT NULL, project_scope TEXT NOT NULL
            )""")
            connection.execute("INSERT INTO plaino_cli_bindings VALUES (?, ?, ?)",
                               (session_id, *desired))


def _contains_credential(value, secret):
    """Inspect decoded submission strings, including mapping keys and tuples."""
    if secret is None:
        return False
    if isinstance(value, str):
        return secret in value
    if isinstance(value, dict):
        return any(_contains_credential(key, secret) or _contains_credential(item, secret)
                   for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_credential(item, secret) for item in value)
    return False


class _EvidenceRejected(ValueError):
    """Explicit acquisition failed before a turn could be proposed."""


def _selected_file_evidence(args):
    if not args.evidence:
        return ()
    from plaino.context import Passage, Source
    from plaino.context_budget import OptionalEvidence
    from plaino.file_tools import ScopedFiles

    try:
        root = Path(args.evidence_root).resolve(strict=True)
        remaining = args.max_evidence_bytes or 65536
        files = ScopedFiles(root, max_source_bytes=args.max_evidence_source_bytes or 1048576,
                            max_read_bytes=remaining)
        selected = []
        for path, start, end in args.evidence:
            inspected = files.inspect_file(path)
            if "error" in inspected:
                raise _EvidenceRejected
            acquired = files.read_file(path, inspected["source"]["revision"], start, end, remaining)
            if "error" in acquired:
                raise _EvidenceRejected
            source = acquired["source"]
            selected.append(OptionalEvidence(Passage(
                Source(root.as_uri(), source["path"], source["revision"], "tool"),
                acquired["start"], acquired["end"], acquired["text"],
            )))
            remaining -= acquired["selected_bytes"]
        return tuple(selected)
    except (OSError, ValueError, RuntimeError):
        raise _EvidenceRejected from None


def _validate_legacy_evidence_archive(path):
    """Reject incomplete archives before the legacy constructor can repair them."""
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        tables = db.execute("""
            SELECT name, type FROM sqlite_schema
            WHERE name IN ('plaino_evidence_meta', 'plaino_evidence_records')
        """).fetchall()
        if dict(tables) != {"plaino_evidence_meta": "table", "plaino_evidence_records": "table"}:
            raise _EvidenceRejected
        versions = db.execute("""
            SELECT singleton, schema_version, typeof(schema_version)
            FROM plaino_evidence_meta
        """).fetchmany(2)
        if versions != [(1, 1, "integer")]:
            raise _EvidenceRejected
        # Check required columns without acquiring any archived original text.
        db.execute("""
            SELECT rowid, scope, source_key, revision, role, original_text
            FROM plaino_evidence_records LIMIT 0
        """)


def _selected_evidence(args):
    selected = list(_selected_file_evidence(args))
    if not args.archive_evidence:
        return tuple(selected)
    from inspect import signature
    from plaino.context import Source
    from plaino.context_budget import OptionalEvidence
    from plaino.evidence_store import EvidenceStore

    try:
        path = Path(args.evidence_archive).resolve(strict=True)
        if not path.is_file():
            raise _EvidenceRejected
        # The archive API predates its optional read-only constructor. Use that
        # capability when present, without replacing storage or retrying errors.
        options = {"read_only": True} if "read_only" in signature(EvidenceStore).parameters else {}
        if not options:
            _validate_legacy_evidence_archive(path)
        archive = EvidenceStore(path, allowed_scopes=args.evidence_scope, **options)
        remaining = (args.max_evidence_bytes or 65536) - sum(
            len(item.passage.text.encode("utf-8")) for item in selected
        )
        for pin in args.archive_evidence:
            passage = archive.select(
                Source(*(pin[name] for name in ("scope", "key", "revision", "role"))),
                start=pin["start"], end=pin["end"], max_selected_bytes=remaining,
            )
            selected.append(OptionalEvidence(passage))
            remaining -= len(passage.text.encode("utf-8"))
        return tuple(selected)
    except (OSError, ValueError, LookupError, RuntimeError, sqlite3.Error):
        raise _EvidenceRejected from None


class _GoverningHistoryMismatch(ValueError):
    """The bound project cannot establish the saved instruction basis."""


class _ReservedInstructionSource(ValueError):
    """A project passage would be indistinguishable from invocation text."""


def _is_process_instruction(passage, process_source):
    return passage.source == process_source and passage.start == 0


def _verify_saved_governing_basis(authority, proposal, session_id, process_source):
    from plaino.context import Passage, Source

    context = proposal["context"]
    binding = context["binding"]
    instructions = context["request"]["instructions"]
    origins, provenance = context["origins"], context["provenance"]
    if (context["schema"] != "plaino.conversation.submission/1"
            or binding["project_scope"] != authority.scope or binding["session_scope"] != session_id
            or not isinstance(instructions, str) or instructions != proposal["request"]["instructions"]
            or not isinstance(origins, list) or not isinstance(provenance, list)
            or not origins or origins[-1] != "current_input"):
        raise _GoverningHistoryMismatch

    passages = []
    cursor = 0
    for index, (origin, entry) in enumerate(zip(origins, provenance, strict=True)):
        if origin != "governing":
            if entry["kind"] == "instruction" or entry["request_path"] == ["instructions"]:
                raise _GoverningHistoryMismatch
            continue
        start, end = entry["request_start"], entry["request_end"]
        separator = "\n\n" if index else ""
        if (index != len(passages) or entry["kind"] != "instruction"
                or type(entry["item_index"]) is not int or entry["item_index"] != index
                or entry["request_path"] != ["instructions"]
                or type(start) is not int or type(end) is not int
                or start != cursor + len(separator) or instructions[cursor:start] != separator
                or not start <= end <= len(instructions)):
            raise _GoverningHistoryMismatch
        passages.append(Passage(Source(**entry["source"]), entry["start"], entry["end"], instructions[start:end]))
        cursor = end
    if cursor != len(instructions):
        raise _GoverningHistoryMismatch

    if passages and _is_process_instruction(passages[-1], process_source):
        passages.pop()
    authority.verify_instruction_basis(binding["authority_revision"], tuple(passages))


def _submission_options(args, prompt, secret, store, turns):
    if args.governing_state is None:
        return {"instructions": args.instructions}
    from dataclasses import asdict
    from plaino.context import Record, Source, select
    from plaino.conversation_context import ConversationBinding, prepare_conversation_context
    from plaino.governing_state import GoverningStore
    from plaino.session import prepare_conversation_history

    process_source = Source(args.project_scope, "cli-process-instructions", "process", "user")
    try:
        authority = GoverningStore(args.governing_state, read_only=True).load(args.project_scope)
        if turns:
            _verify_saved_governing_basis(authority, turns[-1]["request"], args.session_id, process_source)
    except (sqlite3.Error, OSError, KeyError, TypeError, ValueError):
        raise _GoverningHistoryMismatch from None
    if any(_is_process_instruction(rule, process_source) for rule in authority.instructions):
        raise _ReservedInstructionSource

    def passage(scope, key, revision, role, text):
        record = Record(Source(scope, key, revision, role), text)
        return select(record, start=0, end=len(text))

    if args.instructions is not None:
        from dataclasses import dataclass
        from plaino.authority import Authority
        from plaino.context import Passage

        @dataclass(frozen=True, kw_only=True)
        class InvocationAuthority(Authority):
            """Add explicit invocation instructions without adopting a project rule."""

            process_instruction: Passage

            @property
            def instructions(self):
                return super().instructions + (self.process_instruction,)

        authority = InvocationAuthority(
            scope=authority.scope, history=authority.history,
            process_instruction=Passage(process_source, 0, len(args.instructions), args.instructions),
        )
    history = prepare_conversation_history(store.messages(args.session_id))
    prepared = prepare_conversation_context(
        ConversationBinding(args.project_scope, args.session_id, authority.revision),
        authority=authority, current_input=passage(
            args.session_id, "current-input", "current", "user", prompt,
        ),
        recent=tuple(passage(args.session_id, f"message-{i}", "published", m["role"], m["content"])
                     for i, m in enumerate(history)),
        selected=_selected_evidence(args),
        model=args.model, max_items=256, max_bytes=1_000_000, max_request_bytes=2_000_000,
    )
    # Provenance and binding are retained even though they are not wire input.
    # Inspect the complete preparation without JSON escaping or modifying it;
    # the runner still owns public-contract validation and snapshot capture.
    if _contains_credential(asdict(prepared), secret):
        raise ValueError("credential found in governing input")
    if prepared.plan.omitted:
        print(f"plaino: omitted {len(prepared.plan.omitted)} selected evidence range(s) "
              "to fit context limits.", file=sys.stderr)
    return {"prepared_context": prepared, "authority": authority}


def _recovery_status(turns, session_id):
    projected = []
    for turn in turns:
        effects = []
        for effect in turn["effects"]:
            summary = {key: effect[key] for key in ("effect_id", "call_id", "status")}
            call = effect["tool_call"]
            if call.get("type") == "stream_evidence":
                arguments = call.get("arguments")
                observation = arguments.get("observation") if isinstance(arguments, dict) else None
                response_id = observation.get("response_id") if isinstance(observation, dict) else None
                if isinstance(response_id, str) and response_id:
                    summary["response_id"] = response_id
            effects.append(summary)
        projected.append({"turn_id": turn["turn_id"], "status": turn["status"], "effects": effects})
    return {
        "session_id": session_id,
        "turns": projected,
    }


def _direct_receipt(turn_id, effect):
    call_id = f"{turn_id}:reconcile:{effect['effect_id']}"
    marker = {
        "type": "context_reconciliation", "name": "session.reconcile",
        "call_id": call_id, "arguments": {},
    }
    result = effect["result"]
    return (effect["call_id"] == call_id and effect["tool_call"] == marker
            and result.get("schema") == "plaino.session.reconciliation/1"
            and result.get("complete") is True
            and isinstance(result.get("evidence"), dict) and bool(result["evidence"]))


def _direct_reconciled(turn, events):
    if (not events or events[0]["type"] != "proposal" or events[0]["effect_id"] is not None
            or events[0]["data"] != turn["request"]):
        return False
    journal = {}
    for event in events[1:]:
        journal.setdefault(event["effect_id"], []).append((event["type"], event["data"]))
    if len(journal) != len(turn["effects"]):
        return False
    confirmed = False
    for effect in turn["effects"]:
        entries = journal.get(effect["effect_id"])
        if (effect["status"] != "observed" or effect["call_id"] != effect["tool_call"].get("call_id")
                or entries != [("attempt", effect["tool_call"]), ("observation", effect["result"])]):
            return False
        if _direct_receipt(turn["turn_id"], effect) and entries[1][1].get("complete") is True:
            confirmed = True
    return confirmed


def _durable_recovery(runner, session_id):
    """Recognize host receipts without changing generic recovery or turn order."""
    turns = runner.recover(session_id)
    journals = {
        turn["turn_id"]: [] for turn in turns
        if turn["status"] == "proposed" and turn["request"].get("schema") == "plaino.session.proposal/1"
        and any(effect["tool_call"].get("type") == "context_reconciliation" for effect in turn["effects"])
    }
    if journals:
        for event in runner.store.events(session_id):
            if event["turn_id"] in journals:
                journals[event["turn_id"]].append(event)
        for turn in turns:
            if turn["turn_id"] in journals and _direct_reconciled(turn, journals[turn["turn_id"]]):
                turn["status"] = "reconciled"
    return turns


class _NoProvider:
    def stream(self, payload):
        raise RuntimeError("inspection and reconciliation cannot send work")


def _reconcile(args):
    """Require identified operator readback; never infer remote completion."""
    from plaino.store import TurnStore
    from plaino.streaming_store import DurableStreamingTurnRunner

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate reconciliation member")
            value[key] = item
        return value

    def reject_constant(value):
        raise ValueError("nonfinite reconciliation value")

    try:
        _configure_stdio()
        with open(args.reconciliation, "rb") as source:
            raw = source.read(65537)
        if len(raw) > 65536:
            raise ValueError("reconciliation exceeds 64 KiB")
        evidence = json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                              parse_constant=reject_constant)
        # Inspect using a read-only connection first: rejected evidence must not
        # initialize, migrate, repair or create saved state.
        with TurnStore(args.state, read_only=True) as store:
            runner = DurableStreamingTurnRunner(_NoProvider(), store)
            turn = next(t for t in runner.recover(args.session_id)
                        if t["turn_id"] == args.reconcile_turn)
            unknown = [e["effect_id"] for e in turn["effects"] if e["status"] == "unknown"]
            provider, authority = evidence["provider"], evidence["authority"]
            incomplete = provider.get("status") == "incomplete"
            if (evidence["session_id"] != args.session_id
                    or evidence["turn_id"] != args.reconcile_turn
                    or evidence["effect_ids"] != unknown
                    or turn["request"].get("schema") != "plaino.streaming.proposal/1"
                    or turn["status"] != "needs_reconciliation"
                    or provider["status"] not in ("completed", "failed", "cancelled", "incomplete")
                    or evidence["publication"] != {"status": "not_published"}
                    or authority["decision"] != "allow_new_turn"
                    or any(not isinstance(value, str) or not value.strip() for value in (
                        provider["response_id"], provider["readback_id"], authority["actor"],
                    ))
                    or any(e["tool_call"].get("type") not in (
                        "model_request", "stream_publication", "stream_evidence", "stream_reconciliation",
                    ) for e in turn["effects"])):
                raise ValueError("insufficient or mismatched readback")
            retained_incomplete = any(
                isinstance(effect["tool_call"].get("arguments", {}).get("observation"), dict)
                and effect["tool_call"]["arguments"]["observation"].get("terminal_status") == "incomplete"
                for effect in turn["effects"] if effect["tool_call"].get("type") == "stream_evidence"
            )
            if retained_incomplete != incomplete:
                raise ValueError("readback status does not match retained terminal")
            model_effects = [e for e in turn["effects"] if e["tool_call"].get("type") == "model_request"]
            publication_effects = [e for e in turn["effects"] if e["tool_call"].get("type") == "stream_publication"]
            diagnostic_effects = [e for e in turn["effects"] if e["tool_call"].get("type") == "stream_evidence"]
            prior_reconciliations = [e for e in turn["effects"] if e["tool_call"].get("type") == "stream_reconciliation"]
            if incomplete:
                if (turn["response"] is not None or len(model_effects) != 1
                        or len(publication_effects) != 1 or len(diagnostic_effects) != 1
                        or prior_reconciliations or len(turn["effects"]) != 3
                        or len(unknown) != 2 or unknown != [model_effects[0]["effect_id"],
                                                             publication_effects[0]["effect_id"]]):
                    raise ValueError("incomplete reply is not the exact unpublished no-tool case")
                diagnostic = diagnostic_effects[0]
                model = model_effects[0]
                observation = diagnostic["tool_call"].get("arguments", {}).get("observation")
                raw = observation.get("raw_evidence") if isinstance(observation, dict) else None
                terminal = raw[-1] if isinstance(raw, list) and raw else None
                terminal_response = terminal.get("response") if isinstance(terminal, dict) else None
                observed_identity = terminal_response.get("id") if isinstance(terminal_response, dict) else None
                if (diagnostic["status"] != "observed"
                        or diagnostic["tool_call"].get("arguments", {}).get("model_effect_id") != model["effect_id"]
                        or diagnostic["call_id"] != diagnostic["tool_call"].get("call_id")
                        or not diagnostic["call_id"].startswith(args.reconcile_turn + ":evidence:")
                        or observation.get("schema") != "plaino.streaming.observation/1"
                        or observation.get("status") != "incomplete"
                        or observation.get("terminal_status") != "incomplete"
                        or observation.get("response_id") != provider["response_id"]
                        or not isinstance(terminal, dict) or terminal.get("type") != "response.incomplete"
                        or not isinstance(terminal_response, dict)
                        or terminal_response.get("status") != "incomplete"
                        or observed_identity != provider["response_id"]):
                    raise ValueError("retained incomplete terminal does not match readback")
            for effect in turn["effects"]:
                observation = (effect["tool_call"].get("arguments", {}).get("observation")
                               if effect["tool_call"].get("type") == "stream_evidence"
                               else effect["result"])
                if isinstance(observation, dict) and observation.get("response_id") not in (
                    None, provider["response_id"],
                ):
                    raise ValueError("readback identifies another response")
        with TurnStore(args.state) as store:
            runner = DurableStreamingTurnRunner(_NoProvider(), store)
            # Recheck all settlement facts at the serialized write boundary.
            current = next(t for t in runner.recover(args.session_id) if t["turn_id"] == args.reconcile_turn)
            if ([e["effect_id"] for e in current["effects"] if e["status"] == "unknown"] != unknown
                    or current["request"] != turn["request"] or current["response"] != turn["response"]
                    or current["effects"] != turn["effects"]):
                raise ValueError("recovery changed; inspect again")
            runner.reconcile(args.session_id, args.reconcile_turn, evidence)
            status = _recovery_status(_durable_recovery(runner, args.session_id), args.session_id)
            print(json.dumps(status, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception:
        print("plaino: reconciliation rejected or not fully recorded; inspect --state-status. "
              "Supply matching IDs, terminal provider readback, unpublished local outcome and authority. "
              "No automatic retry.", file=sys.stderr)
        return 1


def _state_status(path: str, session_id: str, *, durable=False) -> int:
    try:
        _configure_stdio()
        from plaino.store import TurnStore

        with TurnStore(path, read_only=True) as store:
            if durable:
                from plaino.streaming_store import DurableStreamingTurnRunner
                turns = _durable_recovery(DurableStreamingTurnRunner(_NoProvider(), store), session_id)
            else:
                turns = store.recover(session_id)
        status = _recovery_status(turns, session_id)
        print(json.dumps(status, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception:
        print("plaino: could not inspect saved state; check the file, schema and read permissions.",
              file=sys.stderr)
        return 1


def _saved_conversations(args) -> int:
    """Read saved identities or export inert originals, without chat/recovery I/O."""
    try:
        _configure_stdio()
        from plaino.store import TurnStore
        from plaino.transcript import Limits

        with TurnStore(args.state, read_only=True) as store:
            if args.list_sessions:
                result = {"session_ids": store.sessions(
                    max_sessions=args.max_sessions or 1000,
                    max_metadata_bytes=args.max_session_metadata_bytes or 65536,
                )}
            else:
                count = store.export_transcript(
                    args.session_id, args.export_transcript,
                    limits=Limits(args.max_export_records or 100000,
                                  args.max_export_bytes or 67108864,
                                  args.max_export_record_bytes or 1048576),
                )
                result = {"session_id": args.session_id, "records": count}
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception:
        print("plaino: saved conversation action failed; check the state file, session ID, "
              "destination, permissions and limits.", file=sys.stderr)
        return 1


def main(argv=None, *, components=None) -> int:
    """Run the CLI; components optionally supplies explicit atomic test boundaries.

    components(state_enabled) returns client, registry, runner and store factories.
    No default runtime component is substituted when a prerequisite is missing.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    inventory_limits = args.max_sessions is not None or args.max_session_metadata_bytes is not None
    export_limits = any(value is not None for value in (
        args.max_export_records, args.max_export_bytes, args.max_export_record_bytes,
    ))
    if ((inventory_limits and not args.list_sessions)
            or (export_limits and args.export_transcript is None)):
        parser.error("saved conversation limits require their corresponding action")
    if args.list_sessions or args.export_transcript is not None:
        if (not args.state or not args.state.strip() or not args.session_id.strip()
                or (args.export_transcript is not None and not args.export_transcript.strip())
                or args.prompt is not None or args.stream or args.durable_stream
                or args.instructions is not None or args.governing_state is not None
                or args.project_scope is not None or args.evidence or args.evidence_root is not None
                or args.evidence_archive is not None or args.evidence_scope or args.archive_evidence
                or args.max_evidence_bytes is not None or args.max_evidence_source_bytes is not None
                or args.reconcile_turn is not None or args.reconciliation is not None):
            parser.error("saved conversation actions require --state and cannot send or reconcile")
        return _saved_conversations(args)
    if args.durable_stream and not args.state:
        parser.error("--durable-stream requires --state")
    if (args.governing_state is None) != (args.project_scope is None):
        parser.error("--governing-state and --project-scope must be supplied together")
    if args.governing_state is not None and (
        not args.durable_stream or not args.project_scope.strip()
        or not Path(args.governing_state).is_file()
    ):
        print("plaino: governing chat requires --durable-stream, an existing governing file "
              "and a nonblank project scope.", file=sys.stderr)
        return 2
    evidence_configured = (args.evidence or args.evidence_root is not None
                           or args.evidence_archive is not None or args.evidence_scope or args.archive_evidence
                           or args.max_evidence_bytes is not None
                           or args.max_evidence_source_bytes is not None)
    if evidence_configured and (
        not 1 <= len(args.evidence) + len(args.archive_evidence) <= 64
        or bool(args.evidence) != (args.evidence_root is not None)
        or bool(args.archive_evidence) != (args.evidence_archive is not None)
        or bool(args.archive_evidence) != bool(args.evidence_scope) or len(args.evidence_scope) > 64
        or (args.max_evidence_source_bytes is not None and not args.evidence)
        or not args.durable_stream or args.governing_state is None
        or args.state_status or args.reconcile_turn is not None or args.reconciliation is not None
    ):
        print("plaino: evidence requires governed durable chat and 1 to 64 selections; "
              "files require --evidence-root; archive pins require --evidence-archive "
              "and --evidence-scope.", file=sys.stderr)
        return 2
    if args.reconcile_turn is not None or args.reconciliation is not None:
        if (not args.state or not args.session_id.strip() or not args.reconcile_turn
                or not args.reconciliation or args.prompt is not None or args.state_status
                or args.stream or args.durable_stream or args.instructions is not None
                or args.governing_state is not None):
            parser.error("reconciliation requires --state, --reconcile-turn and --reconciliation only")
        return _reconcile(args)
    if args.state_status:
        if not args.state or not args.state.strip() or not args.session_id.strip():
            print("plaino: --state-status requires --state FILE and a nonblank session ID.", file=sys.stderr)
            return 2
        if args.prompt is not None or args.stream:
            print("plaino: --state-status cannot be combined with a prompt or --stream.", file=sys.stderr)
            return 2
        if args.instructions is not None:
            print("plaino: --state-status cannot be combined with --instructions.", file=sys.stderr)
            return 2
        if args.governing_state is not None:
            parser.error("--state-status cannot be combined with governing configuration")
        if args.durable_stream:
            return _state_status(args.state, args.session_id, durable=True)
        return _state_status(args.state, args.session_id)
    if args.instructions is not None:
        try:
            args.instructions.encode("utf-8", errors="strict")
        except UnicodeEncodeError:
            print("plaino: --instructions must contain Unicode scalar text.", file=sys.stderr)
            return 2
    if args.model is None or args.base_url is None:
        parser.error("chat requires --model and --base-url")
    if not args.model.strip() or not args.session_id.strip() or not args.api_key_env.strip():
        print("plaino: model, session ID and credential variable name must not be blank.", file=sys.stderr)
        return 2
    stage = "input"
    try:
        _configure_stdio()
        with ExitStack() as resources:
            runner = client = None
            secret = None
            for prompt in _prompts(args.prompt, args.max_prompt_bytes):
                if runner is None:
                    stage = "configuration"
                    secret = None if args.anonymous else os.environ.get(args.api_key_env)
                    if not args.anonymous and (not secret or not secret.strip()):
                        print("plaino: set the credential environment variable named by --api-key-env.",
                              file=sys.stderr)
                        return 2
                    if secret is not None and any(secret in value for value in (
                        args.model, args.base_url, args.session_id, args.state or "", prompt,
                        args.instructions or "", args.governing_state or "", args.project_scope or "",
                        args.evidence_root or "", *(path for path, _, _ in args.evidence),
                        args.evidence_archive or "",
                    )):
                        print("plaino: credential material is only accepted through the transport environment.",
                              file=sys.stderr)
                        return 2
                    stage = "components"
                    Client, Registry, Runner, Store = (components or _components)(args.state is not None)
                    compose = _streaming_component() if args.stream and not args.durable_stream else None
                    stage = "state"
                    store = Store(args.state) if args.state is not None else None
                    if store is not None:
                        resources.callback(store.close)
                        try:
                            store.create_session(args.session_id)
                        except sqlite3.IntegrityError as error:
                            # The public create operation is not idempotent.
                            # Only an existing session is safe to continue.
                            if error.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY:
                                raise
                        if callable(getattr(store, "recover", None)):
                            _bind_project(args.state, args.session_id, args.governing_state, args.project_scope)
                    stage = "configuration"
                    transport = Client(base_url=args.base_url, api_key=secret, timeout=args.timeout)
                    if args.durable_stream:
                        from plaino.streaming_store import DurableStreamingTurnRunner
                        client = _DurableReplyClient(transport, secret)
                        runner = DurableStreamingTurnRunner(client, store)
                    else:
                        client = (_StreamingReplyClient(transport, secret, compose) if args.stream
                                  else _ReplyClient(transport, secret))
                        runner = Runner(client, tools=Registry(), store=store)
                if secret is not None and secret in prompt:
                    print("plaino: credential material cannot be sent as a prompt.", file=sys.stderr)
                    return 2
                stage = "turn"
                client.response = None
                if args.durable_stream:
                    recovered = _durable_recovery(runner, args.session_id)
                    if any(turn["status"] not in ("published", "reconciled") for turn in recovered):
                        status = _recovery_status(recovered, args.session_id)
                        print("plaino: retained outcomes require inspection; no work sent. "
                              "Use --state-status --durable-stream, then explicit reconciliation.", file=sys.stderr)
                        print(json.dumps(status, ensure_ascii=False, allow_nan=False), file=sys.stderr)
                        return 1
                    options = _submission_options(args, prompt, secret, store, recovered)
                    del recovered
                    result = runner.run(args.session_id, prompt, model=args.model, **options)
                    if client.pending:
                        print(client.pending, end="", flush=True)
                        client.pending = ""
                    text = "" if client.preview_received else "".join(
                        m["content"] for m in result.publication["messages"] if m["role"] == "assistant"
                    )
                    print(text, flush=True)
                    stage = "input"
                    continue
                try:
                    # Omission retains the original injected runner contract.
                    options = {} if args.instructions is None else {"instructions": args.instructions}
                    runner.run(args.session_id, prompt, model=args.model, **options)
                except Exception as error:
                    if args.stream and isinstance(error.__cause__, _IncompleteStream):
                        print(flush=True)
                        print("plaino: provider returned an incomplete response; chat stopped. No automatic retry.",
                              file=sys.stderr)
                        return 0
                    raise
                # A nonempty accepted delta owns presentation even when its
                # credential-prefix suffix was held back. Otherwise use the
                # admitted snapshot only after the runner has published it.
                reply = ("" if args.stream and client.preview_received else
                         _reply_text(client.response, allow_empty=args.stream))
                stage = "output"
                print(reply, flush=True)
                stage = "input"
            stage = "state"
        return 0
    except KeyboardInterrupt:
        detail = "; remote completion is unknown" if stage == "turn" else ""
        print(f"\nplaino: interrupted{detail}. No automatic retry.", file=sys.stderr)
        return 130
    except _PromptTooLarge:
        print("plaino: prompt exceeds --max-prompt-bytes; chat stopped. No automatic retry.",
              file=sys.stderr)
        return 1
    except _ReservedInstructionSource:
        print("plaino: project rule uses the reserved invocation source; no work sent. "
              "Adopt the rule with a distinct source before continuing.", file=sys.stderr)
        return 1
    except _GoverningHistoryMismatch:
        print("plaino: governing history mismatch; no work sent. Restore the project history "
              "or use a new session ID.", file=sys.stderr)
        return 1
    except _EvidenceRejected:
        kind = "archive" if args.archive_evidence else "file"
        print(f"plaino: selected {kind} evidence rejected; check root-relative paths, UTF-8, "
              "character ranges, byte limits and source revisions. No work sent; no automatic retry.",
              file=sys.stderr)
        return 1
    except Exception:
        # Provider bodies, exception strings and paths can contain credentials.
        # Keep diagnostics stable; detailed original evidence belongs to its owner.
        messages = {
            "input": "could not read a nonblank prompt; use UTF-8 input.",
            "configuration": "invalid provider configuration; check model, base URL and credential.",
            "components": "required runtime components are unavailable; install a complete plaino build.",
            "state": "local state operation failed; check the file and its permissions.",
            "turn": ("stream failed; displayed text is partial. Check provider availability and local state. "
                     "No automatic retry." if args.stream or args.durable_stream else
                     "turn failed; check provider availability and local state. No automatic retry."),
            "output": "could not write the reply or close local state.",
        }
        print("plaino: " + messages[stage], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
