# Continue saved chat with Ollama

To change providers without losing the published conversation, start with a
saved, ungoverned `chat` session from [direct CLI chat](cli.md) (`--state
chat.sqlite`). Close that process first. Run this host from the same directory
with plainO installed. Replace `local-model` with a text model available at
your trusted endpoint. **Running the example sends the published history**,
current instructions and new prompt to that endpoint.

```python
from plaino.ollama_stream import OllamaChatStream
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.store import TurnStore

def preview(output):
    if output.event_type == "response.output_text.delta":
        print(output.event.text, end="", flush=True)

provider = OllamaChatStream("http://127.0.0.1:11434/api/chat", timeout=30)
with TurnStore("chat.sqlite") as store:
    runner = DurableStreamingTurnRunner(provider, store)
    result = runner.run("chat", "Continue from the saved exchange.", model="local-model",
                        instructions="Answer in one sentence.", on_output=preview)
    print("\nPublished turn:", result.turn_id)
```

The durable runner owns publication and restart recovery. Serialize access to
the session. A successful turn appends the new exchange once. Old invocation
instructions are not replayed. The ordinary CLI still uses Responses; changing
its base URL alone does not select this adapter.

## Governed CLI continuation with a selected original

A host can select the same adapter for the existing governed durable CLI. Start
with plainO installed and a saved session bound to its existing `GoverningStore`
and project (see [governed CLI chat](cli.md)). Close its previous writer first.
Keep the same state file, session, governing file and project on reentry. The
current adopted rules are reloaded for every deliberate prompt; switching
providers does not adopt a new rule or reset the conversation.

Save this host as `local_chat.py` outside the package checkout:

```python
from plaino.cli import main
from plaino.ollama_stream import OllamaChatStream
from plaino.session import TurnRunner
from plaino.store import TurnStore
from plaino.tools import ToolRegistry

def local(*, base_url, timeout, api_key):
    return OllamaChatStream(base_url, timeout=timeout)

raise SystemExit(main(components=lambda state: (local, ToolRegistry, TurnRunner, TurnStore)))
```

For example, after explicitly correcting project `release` from `Use Python
3.13` to `Use Python 3.14`, select only characters `[0,15)` from an archived
`old/notes/r1` user original beginning `Use Python 3.13`. The archive must already
exist; selection is an explicit pin, not a latest-revision lookup. Run in the
saved conversation's directory using PowerShell:

```powershell
$env:LOCAL_CHAT_KEY = 'local-endpoint-only'
$pin = '{"scope":"old","key":"notes","revision":"r1","role":"user","start":0,"end":15}'
python local_chat.py --durable-stream --state chat.sqlite --session-id chat --governing-state rules.sqlite --project-scope release --base-url http://127.0.0.1:11434 --model local-model --api-key-env LOCAL_CHAT_KEY --evidence-archive archive.sqlite --evidence-scope old --archive-evidence $pin 'Historical target?'
```

Replace `local-model` with an available text model. This invocation **sends** the
current rule, selected evidence envelope, published dialogue and new question to
the chosen endpoint, in the prepared context's order. The CLI still requires its
credential environment variable for admission; this local-only placeholder is
not forwarded by OllamaChatStream. Do not supply an unrelated upstream secret.

The leading native system message contains the current `3.14` rule. The `3.13`
quote stays a literal user-message JSON evidence envelope with its original
scope, key, revision, role and half-open character coordinates. The journal
retains the canonical `input_text` parts, binding, authority revision and
provenance, not flattened native messages. GoverningStore retains both explicit
adoptions; native presentation does not adopt the quote. A provider's actual
answer is not guaranteed to follow these instructions.

For a later prompt, reopen this host with the same binding but omit
`--evidence-archive`, `--evidence-scope` and `--archive-evidence` unless selecting
again. Published dialogue appears once; the optional evidence envelope is not
silently replayed as dialogue. Inspection and opening the saved conversation do
not send work. The CLI, TurnStore and DurableStreamingTurnRunner remain the
owners of binding, history, publication and recovery; this host only chooses a
transport.

## Standalone contract

`OllamaChatStream(endpoint)` accepts an explicit HTTP(S) origin or its
`/api/chat` URL, without credentials, query or fragment. No key is read or
forwarded. Default limits are `timeout=60` seconds per socket operation,
`max_request_bytes=1048576`, `max_line_bytes=262144` and
`max_response_bytes=8388608`. `max_request_bytes` admits the complete encoded
native POST body: model, system instructions, all history and selected text,
field names, JSON escaping and UTF-8 bytes. An exact-limit body is admitted;
one byte less refuses before a connection. It is not a canonical-request size
estimate. Response limits count NDJSON bytes including line terminators; HTTP
framing is excluded. The runner independently bounds retained events.

For chunked HTTP, the adapter checks the CRLF after each data chunk when it
needs more bytes. A malformed separator raises `ResponsesProtocolError` before
any later text or completion is delivered. A record split at that boundary is
not admitted without its newline. After accepting a terminal record the
adapter closes the connection without reading unused framing. Valid chunk
extensions and non-chunked responses remain supported.

`validate_request(payload)` returns a detached request without I/O. `stream`
validates eagerly and sends one POST on first iteration; close the iterator if
stopping early. No redirects or retries. Supply `model` and `input` (a string
or ordered system/user/assistant messages). Message content may be a string
or a nonempty ordered list of exact `{"type":"input_text","text": str}` parts.
Part texts are concatenated without separators, trimming or envelope rewriting;
empty strings and whitespace are preserved. Validation detaches the message
list, message dictionaries, content lists and part dictionaries while retaining
the original representation. Mutating caller-owned parts after validation does
not change that admitted request. Creating a stream captures its native bytes
without submitting them. Unsupported, mixed or extra-field parts are refused
before HTTP submission. Optional string `instructions` becomes the first
system message. The adapter always sends `stream: true`; tools, parent IDs,
multimodal content and non-text parts are unsupported.

The `application/x-ndjson` stream must contain newline-terminated UTF-8 JSON
objects with a consistent native model, boolean `done` and text-only assistant
messages. The final message can be omitted after text. Only `done: true` with
`done_reason` absent or `stop` and accumulated text completes the answer;
`length` is incomplete, including a terminal assistant message with `content: ""`
before any text. That case emits only `response.incomplete`, with the native
record, reported model, local correlation ID and exact reported counts (including
zero output tokens); it invents no text or delta. An empty `stop`, a missing
message before text, invalid counts, a missing terminal or damaged framing cannot
stand in for this explicit cutoff. `provider_evidence` retains native records on
delta and terminal events. A final line carrying text is the source of both its
preview and the terminal snapshot. If preview delivery fails, the admitted
delta still retains that line, but no completion is published. Only the
terminal snapshot maps `prompt_eval_count` and `eval_count` to
input and output tokens respectively; missing counters are not estimated.
`local:ollama:` IDs correlate events locally, not remote readback or cancellation.

On interruption, displayed text is only a preview. Inspect the retained
unknown effects with `python -m plaino.cli --state chat.sqlite --state-status
--durable-stream`. Do not replay or use a local ID as provider proof. The
adapter cannot establish remote settlement; unresolved work remains fenced.

An explicit textless cutoff is retained in the same durable diagnostic as a
nonempty incomplete reply; the CLI exits 1 without publishing an empty answer.
After independently checking the terminal and local nonpublication, an operator
may supply the existing matching incomplete reconciliation receipt: both unknown
effect IDs in order, the retained response ID, a readback reference,
`publication.status: "not_published"` and a named `allow_new_turn` decision.
See the [CLI receipt format](cli.md). Submit it with `--state chat.sqlite
--reconcile-turn TURN_ID --reconciliation readback.json`, without `--durable-stream`.
This is a local attestation, not remote lookup or settlement. Status inspection,
blocked prompts and mismatched receipts send nothing and leave the journal
unchanged. Reconciliation neither publishes nor replays; only a deliberate new
question proceeds under current rules, using published history and newly selected
evidence, not the interrupted prompt or its optional selection.

For a governed interrupted turn, reopening retains the exact prepared request,
its binding and evidence provenance, admitted native preview records and the
unresolved model and publication effects. For example, if the separator after
`Version: ` is damaged, the CLI exits 1 with only that preview, even if a valid
final record follows. Status reports `needs_reconciliation`. The failed turn
adds nothing to conversation history. An explicit retry
reports `retained outcomes require inspection; no work sent` without submitting
another request. Earlier published exchanges remain intact. Provider-independent
preflight and reconciliation semantics are unchanged.

The installed loopback checks exercise native byte admission, governed provider
replacement, selected-quote retention, reopened history and interruption fencing
through real HTTP and SQLite with scripted replies. They do not establish live
Ollama model behavior, instruction following, remote completion or settlement.

Run the focused checks with:

```text
python -B -m pytest tests/test_ollama_stream.py -q -W error -p no:cacheprovider -o pythonpath=src
```
