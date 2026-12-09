"""Direct terminal chat. Importing this module does not start a session or I/O."""

import argparse
from contextlib import ExitStack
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
            if "expected one argument" in message:
                detail = "expected one argument"
            elif "ignored explicit argument" in message:
                detail = "explicit value is not accepted"
            else:
                detail = "invalid value"
            message = f"{option}: {detail}"
        else:
            # Keep future argparse diagnostics safe even when they do not use
            # the current ``argument --option`` spelling.  This fallback only
            # strips quoted values; the stable parser text remains actionable.
            message = re.sub(r"'[^']*'|\"[^\"]*\"", "[value]", message)
        super().error(message)


def _timeout(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("timeout must be a positive number") from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("timeout must be finite and positive")
    return seconds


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
    parser.add_argument("--model", required=True, help="explicit provider model name")
    parser.add_argument("--base-url", required=True, type=_base_url, help="API base URL (before /responses)")
    parser.add_argument("--timeout", type=_timeout, default=60.0, metavar="SECONDS")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", metavar="NAME",
                        help="environment variable containing the credential (default: OPENAI_API_KEY)")
    parser.add_argument("--state", metavar="FILE", help="optional local TurnStore database")
    parser.add_argument("--session-id", default="chat", metavar="ID",
                        help="conversation identity (default: chat); reuse with --state to continue")
    return parser


def _prompts(prompt: str | None):
    if prompt is not None:
        if not prompt.strip():
            raise ValueError("prompt must not be blank")
        yield prompt
        return
    while True:
        if sys.stdin.isatty():
            print("You> ", end="", file=sys.stderr, flush=True)
        line = sys.stdin.readline()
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
        return {_redact(key, secret): _redact(item, secret) for key, item in value.items()}
    return value


def _redact_assistant_fragments(value, secret: str):
    """Redact credentials spanning adjacent assistant content blocks.

    Providers may fragment one logical response across multiple ``output_text``
    blocks.  Redacting each block independently lets a credential straddle the
    boundary and reach the runner's durable publication path.  The response has
    already been detached by ``_redact``; collapsing the sanitized logical text
    into the first block keeps the joined assistant text intact while preserving
    all non-text content and metadata.
    """
    if isinstance(value, list):
        for item in value:
            _redact_assistant_fragments(item, secret)
        return
    if not isinstance(value, dict):
        return
    output = value.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            run = []
            for part in [*content, None]:
                field = None
                if isinstance(part, dict):
                    if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                        field = "text"
                    elif part.get("type") == "refusal" and isinstance(part.get("refusal"), str):
                        field = "refusal"
                if field is None:
                    if len(run) > 1:
                        joined = "".join(item[field_name] for item, field_name in run)
                        joined = joined.replace(secret, "[redacted]")
                        first, first_field = run[0]
                        first[first_field] = joined
                        for item, field_name in run[1:]:
                            item[field_name] = ""
                    run = []
                else:
                    run.append((part, field))
    for child in value.values():
        _redact_assistant_fragments(child, secret)


def _safe_redact(value, secret: str):
    detached = _redact(value, secret)
    _redact_assistant_fragments(detached, secret)
    return detached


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
            for field in ("response", "event"):
                evidence = getattr(error, field, None)
                if isinstance(evidence, dict):
                    setattr(error, field, _safe_redact(evidence, self.secret))
            raise
        self.response = _safe_redact(response, self.secret)
        return self.response


def _reply_text(response) -> str:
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
    if not parts:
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


def main(argv=None, *, components=None) -> int:
    """Run the CLI; components optionally supplies explicit atomic test boundaries.

    components(state_enabled) returns client, registry, runner and store factories.
    No default runtime component is substituted when a prerequisite is missing.
    """
    args = _parser().parse_args(argv)
    if not args.model.strip() or not args.session_id.strip() or not args.api_key_env.strip():
        print("plaino: model, session ID and credential variable name must not be blank.", file=sys.stderr)
        return 2
    stage = "input"
    try:
        _configure_stdio()
        with ExitStack() as resources:
            runner = client = None
            secret = None
            for prompt in _prompts(args.prompt):
                if runner is None:
                    stage = "configuration"
                    secret = os.environ.get(args.api_key_env)
                    if not secret or not secret.strip():
                        print("plaino: set the credential environment variable named by --api-key-env.",
                              file=sys.stderr)
                        return 2
                    if any(secret in value for value in (
                        args.model, args.base_url, args.session_id, args.state or "", prompt
                    )):
                        print("plaino: credential material is only accepted through the transport environment.",
                              file=sys.stderr)
                        return 2
                    stage = "components"
                    Client, Registry, Runner, Store = (components or _components)(args.state is not None)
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
                    client = _ReplyClient(Client(
                        base_url=args.base_url, api_key=secret, timeout=args.timeout
                    ), secret)
                    runner = Runner(client, tools=Registry(), store=store)
                if secret in prompt:
                    print("plaino: credential material cannot be sent as a prompt.", file=sys.stderr)
                    return 2
                stage = "turn"
                client.response = None
                runner.run(args.session_id, prompt, model=args.model)
                reply = _reply_text(client.response)
                stage = "output"
                print(reply, flush=True)
                stage = "input"
            stage = "state"
        return 0
    except KeyboardInterrupt:
        detail = "; remote completion is unknown" if stage == "turn" else ""
        print(f"\nplaino: interrupted{detail}. No automatic retry.", file=sys.stderr)
        return 130
    except Exception:
        # Provider bodies, exception strings and paths can contain credentials.
        # Keep diagnostics stable; detailed original evidence belongs to its owner.
        messages = {
            "input": "could not read a nonblank prompt; use UTF-8 input.",
            "configuration": "invalid provider configuration; check model, base URL and credential.",
            "components": "required runtime components are unavailable; install a complete plaino build.",
            "state": "local state operation failed; check the file and its permissions.",
            "turn": "turn failed; check provider availability and local state. No automatic retry.",
            "output": "could not write the reply or close local state.",
        }
        print("plaino: " + messages[stage], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
