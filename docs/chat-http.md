# Direct native HTTP chat

With plainO installed, save this host as `native_chat.py`. Only the provider changes; the CLI still owns invocation and presentation, and TurnRunner/TurnStore own continuation/publication. CLI defaults remain Responses. Declare `developer` only when your endpoint/model supports it.

```python
from plaino.chat_completions import ChatCompletionsProvider
from plaino.chat_http import ChatCompletionsHTTPClient
from plaino.cli import main
from plaino.providers import ProviderCapabilities
from plaino.session import TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry


def provider(base_url, api_key, timeout):
    return ChatCompletionsProvider(
        ChatCompletionsHTTPClient(base_url, api_key, timeout),
        capabilities=ProviderCapabilities(
            message_roles={"developer", "user", "assistant"}, instructions=True),
        instruction_role="developer",
    )


def components(state_enabled):
    return provider, ToolRegistry, TurnRunner, TurnStore if state_enabled else None


if __name__ == "__main__":
    raise SystemExit(main(components=components))
```

For an opt-in **live** run, configure `CHAT_PREFIX` (e.g. `https://provider.example/v1`), `CHAT_MODEL` and `CHAT_TOKEN` in your environment for an authorized endpoint. These PowerShell commands each send one prompt and may incur charges; use a fresh journal:

```powershell
$options = @('--base-url', $env:CHAT_PREFIX, '--model', $env:CHAT_MODEL, '--api-key-env', 'CHAT_TOKEN', '--state', 'native.sqlite', '--session-id', 'notes')
python native_chat.py @options --instructions 'Use Python 3.13' 'Which Python?'
python native_chat.py @options --instructions 'Use Python 3.14' 'And now?'
```

The second request contains only the current developer instruction, prior user/assistant history once, and the new prompt. The [adapter](chat-completions.md) retains the entire decoded reply as `provider_evidence`. Protect journals as conversation data.

- `ChatCompletionsHTTPClient(base_url, api_key=None, timeout=60).create(native_request)` uses only the standard library. Construction and rejected requests cause zero I/O. The API prefix must be absolute HTTP(S), with an ASCII/percent-encoded path and no credentials, query or fragment; reserve HTTP for trusted loopback. Timeout is positive, finite, platform-bounded and per socket operation, not a turn deadline. The optional nonempty printable ASCII token (no spaces) goes only in the bearer header. CLI credentials are required unless `--anonymous` is explicit.
- Requests contain exactly `model` (nonblank string), `stream=False` and `messages` (list). Each message contains `role` (system/developer/user/assistant) and `content` (string or ordered `{"type": "text", "text": "..."}` parts). Invalid inputs raise sanitized `ValueError`. Snapshot bounds: depth 64, 100,000 occurrences, 8 MiB ASCII-escaped JSON with default separators; cycles, invalid Unicode and nonfinite numbers are rejected before connecting.
- One create call owns one UTF-8 `application/json` POST to the prefix plus `/chat/completions`, returning a detached complete object. Success bodies are limited to 8 MiB before decoding and must use `application/json` or `application/...+json`, with identity encoding. HTTP/1.0 and HTTP/1.1 are supported; at most eight informational heads precede a final head, each bounded to 64 KiB and 100 fields. HTTP 202/204/205/206, redirects and HTTP failures cannot establish a reply.
- Framing rejects duplicate/conflicting lengths/codings, HTTP/1.0 transfer encoding, invalid controls and incomplete chunks/trailers. Chunk extensions permit legal whitespace around delimiters and quoted-pair HTAB, but not missing delimiters/values, raw or escaped DEL or other invalid controls. Chunk lines are bounded to 64 KiB; trailers to 64 KiB/100 fields. Close-delimited TLS requires orderly EOF. Invalid UTF-8/Unicode, duplicate JSON keys, nonfinite JSON and non-JSON media fail without retaining provider error bodies. Resources close on all paths; errors use `ResponsesProtocolError`/`ResponsesTransportError` from `plaino.responses`.
- There is no retry, redirect following, polling, Responses fallback, streaming, tool execution or remote lookup. After a dropped reply, the saved model effect stays unknown: CLI exits 1 without an answer and fences a reopened successor without resending. Inspect `python native_chat.py --state native.sqlite --session-id notes --state-status`; reconcile with independent evidence before risking another submission.
- From the checkout, run `python -B -m pytest -q -s -W error -o pythonpath=src tests/test_chat_http.py` with test/wheel build prerequisites installed. Real loopback sockets and isolated installed processes verify wire bytes, SQLite reentry and stdout; replies are derived deterministic test responses, not live-service compatibility or model instruction-following evidence.
