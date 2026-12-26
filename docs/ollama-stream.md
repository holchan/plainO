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

## Standalone contract

`OllamaChatStream(endpoint)` accepts an explicit HTTP(S) origin or its
`/api/chat` URL, without credentials, query or fragment. No key is read or
forwarded. Default limits are `timeout=60` seconds per socket operation,
`max_request_bytes=1048576`, `max_line_bytes=262144` and
`max_response_bytes=8388608`. Body budgets count UTF-8 bytes including line
terminators, not HTTP framing. The runner independently bounds retained events.

`validate_request(payload)` returns a detached request without I/O. `stream`
validates eagerly and sends one POST on first iteration; close the iterator if
stopping early. No redirects or retries. Supply `model` and `input` (a string
or ordered system/user/assistant messages with string content). Optional
`instructions` becomes the first system message. The adapter always sends
`stream: true`; tools, parent IDs and multipart messages are unsupported.

The `application/x-ndjson` stream must contain newline-terminated UTF-8 JSON
objects with a consistent native model, boolean `done` and text-only assistant
messages. The final message can be omitted after text. Only `done: true` with
`done_reason` absent or `stop` and accumulated text completes the answer;
`length` is incomplete. `provider_evidence` retains native records on delta
and terminal events. A final line carrying text is the source of both its
preview and the terminal snapshot. If preview delivery fails, the admitted
delta still retains that line, but no completion is published. Only the
terminal snapshot maps `prompt_eval_count` and `eval_count` to
input and output tokens respectively; missing counters are not estimated.
`local:ollama:` IDs correlate events locally, not remote readback or cancellation.

On interruption, displayed text is only a preview. Inspect the retained
unknown effects with `python -m plaino.cli --state chat.sqlite --state-status
--durable-stream`. Do not replay or use a local ID as provider proof. The
adapter cannot establish remote settlement; unresolved work remains fenced.
Loopback tests prove the declared protocol subset, not live model behavior.

Run the focused checks with:

```text
python -B -m pytest tests/test_ollama_stream.py -q -W error -p no:cacheprovider -o pythonpath=src
```
