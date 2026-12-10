"""Direct terminal chat. Importing this module does not start a session or I/O."""

import argparse
import codecs
from contextlib import ExitStack
from copy import deepcopy
import json
import math
import os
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
    parser.add_argument("--instructions", metavar="TEXT",
                        help="current instructions for every prompt in this process (not conversation history)")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", metavar="NAME",
                        help="environment variable containing the credential (default: OPENAI_API_KEY)")
    parser.add_argument("--state", metavar="FILE", help="optional local TurnStore database")
    parser.add_argument("--state-status", action="store_true",
                        help="inspect saved recovery IDs and statuses without sending work; requires --state")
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


def _redact(value, secret: str):
    """Keep an echoed transport credential out of runner-owned evidence too."""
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


def _safe_redact(value, secret: str):
    detached = deepcopy(value)
    _redact_assistant_fragments(detached, secret)
    return _redact(detached, secret)


class _ReplyClient:
    """Observe the last atomic response without depending on a runner result type.

    The runner owns progression and publication. This presentation boundary only
    captures create's agreed response envelope after credential redaction.
    Provider failures retain their category and redacted structured evidence.
    """

    def __init__(self, client, secret: str):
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
        isinstance(item, dict) and item.get("type") == "function_call" for item in output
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


def _state_status(path: str, session_id: str) -> int:
    try:
        _configure_stdio()
        from plaino.store import TurnStore

        with TurnStore(path, read_only=True) as store:
            turns = store.recover(session_id)
        status = {
            "session_id": session_id,
            "turns": [{
                "turn_id": turn["turn_id"], "status": turn["status"],
                "effects": [{key: effect[key] for key in ("effect_id", "call_id", "status")}
                            for effect in turn["effects"]],
            } for turn in turns],
        }
        print(json.dumps(status, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception:
        print("plaino: could not inspect saved state; check the file, schema and read permissions.",
              file=sys.stderr)
        return 1


def main(argv=None, *, components=None) -> int:
    """Run the CLI; components optionally supplies explicit atomic test boundaries.

    components(state_enabled) returns client, registry, runner and store factories.
    No default runtime component is substituted when a prerequisite is missing.
    """
    parser = _parser()
    args = parser.parse_args(argv)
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
                    secret = os.environ.get(args.api_key_env)
                    if not secret or not secret.strip():
                        print("plaino: set the credential environment variable named by --api-key-env.",
                              file=sys.stderr)
                        return 2
                    if any(secret in value for value in (
                        args.model, args.base_url, args.session_id, args.state or "", prompt,
                        args.instructions or "",
                    )):
                        print("plaino: credential material is only accepted through the transport environment.",
                              file=sys.stderr)
                        return 2
                    stage = "components"
                    Client, Registry, Runner, Store = (components or _components)(args.state is not None)
                    compose = _streaming_component() if args.stream else None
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
                    stage = "configuration"
                    transport = Client(base_url=args.base_url, api_key=secret, timeout=args.timeout)
                    client = (_StreamingReplyClient(transport, secret, compose) if args.stream
                              else _ReplyClient(transport, secret))
                    runner = Runner(client, tools=Registry(), store=store)
                if secret in prompt:
                    print("plaino: credential material cannot be sent as a prompt.", file=sys.stderr)
                    return 2
                stage = "turn"
                client.response = None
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
    except Exception:
        # Provider bodies, exception strings and paths can contain credentials.
        # Keep diagnostics stable; detailed original evidence belongs to its owner.
        messages = {
            "input": "could not read a nonblank prompt; use UTF-8 input.",
            "configuration": "invalid provider configuration; check model, base URL and credential.",
            "components": "required runtime components are unavailable; install a complete plaino build.",
            "state": "local state operation failed; check the file and its permissions.",
            "turn": ("stream failed; displayed text is partial. Check provider availability and local state. "
                     "No automatic retry." if args.stream else
                     "turn failed; check provider availability and local state. No automatic retry."),
            "output": "could not write the reply or close local state.",
        }
        print("plaino: " + messages[stage], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
