# Terminal chat

`python -m plaino.cli` sends a single prompt or reads one prompt per line.
It uses one direct `TurnRunner` with a `ResponsesClient` and an empty
`ToolRegistry`. No planner, extra agent, background process or memory pipeline
is required. Importing `plaino.cli` does not load runtime components or make
requests; `--help` works without credentials.

The commands that send prompts require a
complete build containing `plaino.responses`, `plaino.session`, `plaino.tools`
and, for saved conversations, `plaino.store`. Missing components cause a visible
failure, never a substitute implementation.
Opt-in streaming additionally requires `plaino.streaming_turn.StreamingTurn`.

## Commands

Use Python 3.11 or newer with the package installed. To run from a source
checkout instead, set `PYTHONPATH=src` from that checkout (`$env:PYTHONPATH =
'src'` in PowerShell, or `export PYTHONPATH=src` in a POSIX shell).

Set a provider credential in the `CHAT_KEY` environment variable using your
shell or credential manager. The commands below read that variable; they do not
take a credential argument. Replace `YOUR_MODEL` with a model supported by your
configured provider. The base URL is the API prefix before `/responses`.

```console
python -m plaino.cli --help
python -m plaino.cli --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY "Explain a Python context manager."
python -m plaino.cli --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY
```

The last command reads a line, sends it, prints the completed reply, and then
reads another line. Blank lines send nothing. Finish with EOF (Ctrl-D on POSIX;
Ctrl-Z then Enter in a Windows console), or interrupt with Ctrl-C. There are no
slash commands: each nonblank line is user input. A quoted positional prompt
is sent once, including any embedded newlines; stdin is not read in that mode.

Piped input also sends one turn per nonblank line. For example, in PowerShell:

```powershell
"Remember the colour blue.", "Which colour?" | python -m plaino.cli --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY
```

Or in a POSIX shell:

```sh
printf '%s\n' 'Remember the colour blue.' 'Which colour?' | python -m plaino.cli --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY
```

Redirected stdin, stdout and stderr are configured as strict UTF-8 streams by
the command, including on Windows where the process code page may otherwise be
used for pipes. Prompts and replies therefore preserve non-ASCII text. Input
that is not valid UTF-8 is rejected before a turn is sent and exits with code 1.
Use a UTF-8 capable pipe or file for redirected input.

`--max-prompt-bytes BYTES` bounds each new prompt to a positive number of
strict UTF-8 bytes (default `1048576`, or 1 MiB), in both chat modes. For example,
add `--max-prompt-bytes 4096` to admit at most 4 KiB per prompt. The CLI counts
the exact text without truncation or Unicode normalization: `é` uses two bytes
and `🙂` uses four. Positional prompts retain all their text, including embedded
newlines, and are checked before runtime construction or state creation.

For interactive and piped lines, trailing CR/LF removal happens before prompt
byte accounting. LF, CRLF and EOF without a newline are supported. Acquisition
uses finite reads with at most two extra CR/LF framing bytes and one Unicode
character of lookahead (up to four bytes); excessive CR/LF padding also fails
this finite acquisition bound. Stdin bytes are acquired without buffer prefetch
and decoded incrementally, so malformed bytes beyond an established overflow
are not read or decoded. The CLI checks size before skipping whitespace,
so an oversized whitespace-only line fails too. It stops on established overflow
without draining the rejected line, reading a later line, sending a turn or
retrying. Stderr reports
`plaino: prompt exceeds --max-prompt-bytes; chat stopped. No automatic retry.`
and the process exits 1. First-prompt overflow creates no state file or session;
later overflow preserves earlier published turns. Invalid limit values exit 2.
Help and saved-state inspection do not acquire prompts or contact a provider.

This limit covers new CLI input only. It does not limit accumulated conversation
history, the complete provider request, assistant replies or streaming output;
those retain their existing independent limits. It does not change the request,
session or store APIs.

Supply `--instructions TEXT` for current instructions separate from the user's
prompt. The exact string is sent as the Responses `instructions` field for every
prompt submitted by that process, in direct and `--stream` modes. It is never
prepended to a prompt or inserted as a system, developer or conversation message.
Whitespace, line breaks, Unicode and literal backslash-u spellings are preserved
without trimming or normalization. Invalid Unicode scalar text exits 2 before
stdin or state access. Credential-bearing instructions are rejected before
opening the state file, creating a session or proposing a turn.

For example, deliberately replace a rule when continuing a saved conversation:

```console
python -m plaino.cli --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY --state chat.sqlite3 --session-id notes --instructions "Use short sentences." "Explain context managers."
python -m plaino.cli --stream --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY --state chat.sqlite3 --session-id notes --instructions "Corrected rule: include a worked example." "Explain another use."
python -m plaino.cli --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY --state chat.sqlite3 --session-id notes "What else?"
```

The third process omits the field entirely. `--instructions=""` instead sends an
explicitly empty string. Both choices are deliberate: each invocation owns its
current instructions, and omission never reloads an earlier rule. With `--state`,
the original instructions remain in proposal and attempted-request evidence;
canonical conversation history contains the original prompts and assistant text
only. Saved evidence is not adopted as current authority. There is no instruction
file loader or hidden cache. EOF without a prompt still submits nothing, even
when instructions are supplied. These guarantees concern submitted and retained
values, not whether a model follows a rule. Changing instructions does not bypass
the existing recovery fence after an unknown attempt.

Add `--stream` to receive assistant text as it arrives:

```console
python -m plaino.cli --stream --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY "Compare these labels."
```

The option works with a positional prompt, interactive lines, or piped lines.
Accepted assistant text and refusal deltas go to stdout in arrival order,
with each safe portion flushed immediately. Text is a preview until a validated
terminal response arrives. If no nonempty accepted `response.output_text.delta`
or `response.refusal.delta` arrived for that prompt, the CLI displays the
completed answer after the runner returns successfully, including its normal
publication. It uses the already validated, credential-redacted response and
joins recognized assistant `output_text` and `refusal` content in message/content
order, then adds exactly one newline. A stream containing only
`response.completed` therefore displays its answer. Created, unknown, text-done
and item-done events, and empty eligible deltas do not suppress this fallback.

Any nonempty accepted eligible delta suppresses the fallback, even if the
completed snapshot differs or the last credential-prefix fragment was held
back. The CLI keeps the existing preview and adds its success newline without
repeating terminal text. This decision resets for each prompt in a piped or
interactive conversation. Reasoning, tool arguments and provider metadata are
not printed; empty completed output keeps its newline-only presentation.
Streaming uses one Responses request per prompt and never dispatches tools.

`response.completed` permits the runner to publish its normal completed turn.
A validated `response.incomplete` stops chat with exit code 0 and an explicit
incomplete diagnostic on stderr. Its response is retained as an observation
when `--state` is used, without publishing a completed conversation message or
sending the next input line. It keeps preview-only output and does not display
terminal snapshot text. Review that partial result before starting another
turn. EOF or `[DONE]` without a validated terminal is a failure.

Streaming admission uses `StreamingTurnLimits` defaults: at most 1,000 input
events, 1,000 derived output events, 1,000,000 raw JSON characters, 100,000
selected output characters, and 100,000 characters per event. Raw counts include
JSON punctuation and ASCII escaping; selected output includes both previews and
terminal content. All admission budgets count original provider events before
credential redaction, so an echoed credential cannot shrink the charged input.
Structure is limited to depth 32 and 10,000 nodes per event.
The SSE parser independently limits frames to 1 MiB. Exceeding a limit fails
the turn and closes its stream; it does not truncate into a successful answer.

Without `--state`, conversation state belongs to the runner in this process.
To retain a conversation locally and select it again in another process:

```console
python -m plaino.cli --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY --state chat.sqlite3 --session-id notes "Remember the colour blue."
python -m plaino.cli --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY --state chat.sqlite3 --session-id notes "Which colour?"
```

`--state` is a caller-selected SQLite file, not a default home directory.
Its parent directory must exist. The default session ID is `chat`; use a
different `--session-id` for a separate conversation. Before the first submitted
prompt the CLI creates the selected session, or continues it if its primary key
already exists. Other store failures stop the command before provider I/O.
The runner and store own
history, proposal, attempted-effect, observation and publication semantics.
Opening a database does not resend a turn. The CLI does not replay unfinished
work or offer automatic recovery. After an interrupted or failed saved turn,
inspect the store's recovery records before deliberately sending further work;
an interruption does not prove the provider stopped.

## Anonymous local endpoints

For a trusted local or private Responses-compatible endpoint that requires no
credential, explicitly select `--anonymous` instead of `--api-key-env`:

```console
python -m plaino.cli --anonymous --model YOUR_LOCAL_MODEL --base-url http://127.0.0.1:8000/v1 "Explain a Python context manager."
python -m plaino.cli --anonymous --stream --model YOUR_LOCAL_MODEL --base-url http://127.0.0.1:8000/v1 "Compare these labels."
python -m plaino.cli --anonymous --durable-stream --state local-chat.sqlite3 --session-id notes --model YOUR_LOCAL_MODEL --base-url http://127.0.0.1:8000/v1 "Remember the colour blue."
python -m plaino.cli --anonymous --durable-stream --state local-chat.sqlite3 --session-id notes --model YOUR_LOCAL_MODEL --base-url http://127.0.0.1:8000/v1 "Which colour?"
```

This uses the same public `ResponsesClient` with `api_key=None`, without looking
up a credential environment variable or sending an `Authorization` header.
`--anonymous` and an explicit `--api-key-env` are mutually exclusive. It does not
select a model or endpoint automatically, restrict requests to loopback, or
authenticate the selected endpoint. Use an endpoint you trust with the input.
Environment credentials are ignored, not scanned or used to redact text in this
mode; do not include secrets in prompts, governing rules or selected evidence.

Credential-backed chat remains the default, including for loopback URLs. Without
`--anonymous`, a missing credential fails with exit code 2 before session state
creation or an HTTP request. Anonymous mode also works with governed durable
chat and explicit archive pins described below; authority, provenance and
recovery checks are unchanged. Reopen with the same state, session and governing
binding. A disconnected stream prints partial output, retains the unknown turn,
and fences successor submissions across process restart. Inspect it using
`--durable-stream --state local-chat.sqlite3 --session-id notes --state-status`;
do not retry until the retained outcome has been explicitly reconciled.

## Inspect saved recovery state

For the durable streamed composition described below, add `--durable-stream` to
inspection so reconciled turns are distinguished from unpublished streams.

After an interrupted or failed saved chat, inspect the selected session:

```console
python -m plaino.cli --state-status --state chat.sqlite3 --session-id notes
```

This mode requires an existing compatible state file. It opens SQLite in
read-only mode, calls `TurnStore.recover`, and prints one JSON object. It needs
no model, base URL, credential or stdin input and does not load the model runtime.
A positional prompt, `--stream` or `--instructions` (including explicitly empty
text) is rejected with exit code 2 before state access, stdin or credential
lookup. The default session is `chat`; a session with no saved turns returns an empty `turns` list
without creating a session.

To try interruption and inspection entirely offline, run these commands once in
a directory without `interrupted.sqlite3`. The first command records an attempt
and deliberately exits with code 23, simulating a crash before an observation.
It does not execute a tool or send a provider request.

```console
python -c "import os; from plaino.store import TurnStore; s = TurnStore('interrupted.sqlite3'); s.create_session('chat'); s.begin_turn('chat', 'turn-1', {'input': 'Example'}); s.record_attempt('turn-1', 'effect-1', {'call_id': 'call-1', 'name': 'example', 'arguments': {}}); os._exit(23)"
python -m plaino.cli --state-status --state interrupted.sqlite3
```

Expected inspection output (exit code 0):

```json
{"session_id": "chat", "turns": [{"turn_id": "turn-1", "status": "needs_reconciliation", "effects": [{"effect_id": "effect-1", "call_id": "call-1", "status": "unknown"}]}]}
```

Turns and effects retain recovery order. Only session/turn/effect/call IDs and
statuses are included. Requests, responses, conversation text, tool names,
arguments, results and telemetry are omitted. An observed but unpublished turn
still has status `proposed`; an unobserved attempt makes its turn
`needs_reconciliation`. Successful inspection exits 0 even when reconciliation
is needed. Missing files, directories, incompatible schemas and read failures
exit 1 with a stable diagnostic that excludes saved payloads and file paths.

For older saved turns, the next step is caller-owned reconciliation: use these local locators to
inspect the original evidence and independently check the external operation's
actual outcome before deciding on further action. IDs are neither permission
to execute nor proof of provider completion. Inspection changes no saved state
and does not dispatch, settle, resume or retry work. See [store recovery](store.md).

## Governed durable streaming

Use an existing `GoverningStore` containing explicitly adopted project rules
(see [governing state](governing-state.md)). The CLI reads those decisions;
it never infers adoption from chat. Select the project and state explicitly:

```console
python -m plaino.cli --durable-stream --state chat.sqlite3 --session-id notes --governing-state rules.sqlite3 --project-scope catalogue --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY "Where do drafts go?"
```

Repeat the same configuration to continue `notes`, or choose a new session ID
to begin another conversation under the same project. The resolved governing
file path and project scope are persisted as the session's binding. Changing or
omitting either on reentry is rejected; use a new session ID for a new binding.
An existing unbound conversation cannot be retroactively bound. Keep the files
at their selected locations. Serialize processes using the same session,
including reconciliation: the runner has no cross-process session lease.

After the unresolved-work check, each prompt opens the existing governing
store read-only, including between piped lines. A new session can start with
a valid empty project. On return, the CLI checks the latest proposal in the
bound session, even if explicitly reconciled rather than published. Missing
context stops the prompt; the CLI never falls back to an older turn. Its project
and session binding, instruction locations, literal rules and source ranges
must match the active project instructions at the saved revision. The CLI
checks a trailing process instruction separately and never restores it.
Selected evidence and published messages do not supply project rules.

The CLI reserves the project-scoped `cli-process-instructions` source with
revision `process`, role `user` and start offset zero for `--instructions`.
It refuses an active project rule with this exact identity before sending,
even without `--instructions`. Adopt the rule with a distinct source instead.
This restriction belongs to CLI admission, not `GoverningStore`. Older turns
that used this exact identity for a project rule cannot be distinguished from
invocation text by their saved provenance alone.

`governing history mismatch` means the CLI could not verify that basis. It
exits 1 without sending the prompt, recording a new turn or repairing the
governing database. Restore the original history at the bound path to continue,
or deliberately choose a new `--session-id` for a different valid project
history. This check cannot authenticate a file or distinguish histories with
identical active passages at that revision. See [instruction basis](authority.md#check-the-instructions-behind-a-saved-turn).

The new request uses the current end of that same snapshot, so later
corrections and revocations take effect. `prepare_conversation_context` supplies complete context with
explicit project/session/revision binding. History comes from the durable
runner's published conversation and the new input occurs exactly once.
The CLI submits `prepared_context` and `authority` to the runner, retaining the
exact binding, original source identities/ranges and origin labels in the
proposal's `context` member before provider I/O. Prepared messages use Responses
content blocks (`input_text`); local provenance metadata does not enter the wire.
Before the runner can create any proposal, attempt or event, the CLI checks
decoded strings and mapping keys across the complete preparation, including
binding, source provenance and context passages. A credential in governing text
or a source identity is rejected even when it contains quotes or backslashes;
the CLI neither redacts governing instructions nor alters their provenance.
Historical rules stay history. Optional
`--instructions TEXT` is appended after project rules for this process only;
its distinct `cli-process-instructions` source has revision `process`. It extends
only the invocation authority's instructions; the project's revision, decisions
and database remain unchanged. Empty and whitespace text preserve their exact
contents, including the separator after project rules. It does not reload on
reentry unless explicitly supplied. Without governing options, `--durable-stream`
also supports ordinary saved chat with only explicit process instructions.
The preparation limits are 256 items, 1,000,000 UTF-8 passage bytes and 2,000,000
wire bytes; overflow fails rather than dropping a rule. The durable runner
independently bounds the entire request to 1,000,000 JSON characters and uses
the stream limits listed above. No tool handlers or persisted grants are loaded.

### Explicit file evidence

Add `--evidence-root DIR` and repeat `--evidence PATH:START:END` to acquire
selected local file ranges for each deliberate prompt in governed durable chat:

```console
python -m plaino.cli --durable-stream --state chat.sqlite3 --session-id notes --governing-state rules.sqlite3 --project-scope catalogue --evidence-root artifacts --evidence notes.txt:0:120 --evidence reports/result.txt:10:40 --max-evidence-bytes 4096 --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY "Compare these selected passages."
```

Create the UTF-8 files and choose ranges that exist before using this example.
Paths are exact root-relative names with forward slashes, without traversal,
absolute paths, wildcards or links. Offsets are half-open Python Unicode
character indices, not lines, bytes or UTF-16 code units. No newline conversion,
trimming or replacement decoding occurs. Empty ranges are allowed. At most 64
selections are accepted; duplicates remain distinct occurrences in argument order.
Evidence options require `--durable-stream`, `--state`, `--governing-state` and
`--project-scope`; they cannot accompany inspection or reconciliation.

The CLI uses [ScopedFiles](file-tools.md) directly to inspect and then read each
range at prompt submission. Each whole source must be valid UTF-8 and fit
`--max-evidence-source-bytes` (default 1,048,576 bytes). The sum of selected UTF-8
bytes, including repeated ranges, must fit `--max-evidence-bytes` (default 65,536
bytes). Both options require positive integers. A change between inspection and
read, invalid path, invalid range, invalid encoding or acquisition overflow stops
chat with exit code 1 before a new proposal, provider request or publication.
Stderr reports:

```text
plaino: selected file evidence rejected; check root-relative paths, UTF-8, character ranges, byte limits and source revisions. No work sent; no automatic retry.
```

Review the file and offsets, then explicitly invoke chat again to acquire its
current revision. A later prompt also acquires anew; no file snapshot is cached
or restored from history. Changes after successful acquisition do not rewrite
that submitted evidence. Help, blank input and EOF perform no acquisition.
There is no directory scan, model tool dispatch, extra file store or rule adoption.

Each acquired range becomes `OptionalEvidence`. The Responses input contains a
JSON evidence envelope with the resolved root's file URI as source scope, exact
relative path as source key, `sha256:` revision of all original file bytes,
origin role `tool`, original character offsets and exact selected text. These
fields and the `selected` origin survive in the durable proposal's prepared
provenance. File contents remain evidence; current adopted project rules and
explicit process instructions supply the separate `instructions` field.
The full preparation, including omitted passages, is checked for transport
credentials before durable evidence is written.

Acquisition limits reject excessive selections without truncation. Independently,
context preparation may omit an optional passage whole to fit item, passage-byte
or complete-request limits; stderr reports the number omitted. Complete current
rules, published conversation and new input remain required. Required overflow
fails instead of dropping history or instructions. Only admitted passages enter
the request and its retained provenance. Ordinary chat without evidence options
keeps its existing behavior.

### Explicit archived originals

Select saved originals from an existing [EvidenceStore](evidence-store.md) with
`--evidence-archive FILE`, an explicit `--evidence-scope ID` allowlist, and one
`--archive-evidence JSON` per exact source range. These options require governed
durable chat. For example, in Windows PowerShell 5.1, after archiving a user
original under the shown pin:

```powershell
$pin = '{"scope":"old-chat","key":"python","revision":"rev-1","role":"user","start":7,"end":22}'
$pinArgument = $pin.Replace('"', '\"')
python -m plaino.cli --durable-stream --state chat.sqlite3 --governing-state rules.sqlite3 --project-scope catalogue --evidence-archive originals.sqlite3 --evidence-scope old-chat --archive-evidence $pinArgument --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env CHAT_KEY "Compare this original with our current rule."
```

The replacement preserves JSON quotes through Windows PowerShell 5.1's native
argument marshalling. With PowerShell 7.3 or later in `Standard` argument-passing
mode, pass `$pin` directly instead.

The example selects `Use Python 3.13` from `Prior: Use Python 3.13!`.
If the project has accepted `Use Python 3.14`, that current rule remains the
literal `instructions` value; the selected original enters a user-role JSON
evidence envelope. Its original scope, key, revision, role and character offsets
survive in durable prepared-context provenance. Selecting an original does not
adopt it as a rule or copy it into canonical conversation history.

Each JSON argument must be an object with exactly `scope`, `key`, `revision`,
`role`, `start` and `end`. Identity fields are nonblank Unicode strings; offsets
are nonnegative integers with `start <= end`, using the same half-open character
indices as file evidence. Duplicate JSON members and unknown fields are rejected.
Each argument is limited to 4,096 UTF-8 bytes. Repeat `--evidence-scope` at most
64 times (each ID at most 4,096 UTF-8 bytes). This explicit allowlist controls
acquisition; it is caller policy, not archive authentication.

At most 64 file and archive ranges combined are allowed. One aggregate
`--max-evidence-bytes` allowance (default 65,536 UTF-8 bytes) covers all selected
text, including duplicate occurrences. File ranges are acquired first in their
argument order, followed by archive ranges in their argument order, regardless
of option interleaving. Both retain their original source identities.
`--max-evidence-source-bytes` applies only to files and requires a file selection.
Archive acquisition uses `EvidenceStore.select` with the remaining allowance;
it can scan a large selected original incrementally without retaining its whole
body. It does not rank results, discover originals or select a latest revision.

Every deliberate prompt reacquires the exact supplied pin. Reopening the
conversation requires supplying the selection again; adding a later archive
revision never changes the selected revision. Missing pins, denied scopes,
role conflicts, invalid ranges and byte overflow stop with exit 1 before a new
turn, proposal, attempt or provider entry. Malformed selection/configuration
exits 2. Credential-bearing selected text or provenance is rejected before
submission, including passages omitted by the request budget. Existing history
and archive originals are preserved. Archive acquisition errors report
`selected archive evidence rejected` without echoing private values. Check the
archive, scope allowlist, exact identity, range and aggregate allowance before
deliberately trying again.

Only selected originals are acquired. Help and EOF acquire no originals and
send nothing. The CLI uses archive read-only mode when the installed
`EvidenceStore` exposes it. With earlier archive versions, the CLI validates the
existing version-1 metadata and required tables/columns through a read-only
connection before using the legacy constructor. Missing or invalid schema is
rejected; selection does not initialize or repair archives. Optional context/request-budget
omission uses the same explicit stderr count as file evidence and preserves
current governing instructions.

This composition retains bounded sanitized stream events, telemetry, partial
diagnostics and separate model/publication attempts. Original events are charged
against limits before credential redaction. Provider-declared failures raised by
the transport pass the same original-event
admission and collision checks before sanitized exception evidence is retained.
Successful sanitization preserves the provider failure category. Rejected evidence
cannot settle an attempt or publish an answer.

Completed terminals containing tool proposals are rejected before publication,
even when they also contain assistant text. This composition cannot continue
tools; it exits 1, stops input and retains the recovery fence without dispatch.
Accepted deltas are previews; terminal-only replies display after durable
publication. A partial stream,
including a provider `incomplete` terminal, exits 1 and fences the session.
Reopening inspects outcomes before a proposal or request: unresolved turn and
effect IDs/statuses appear on stderr. A new rule cannot bypass the fence.
An explicitly retained `response.incomplete` may be reconciled only when the
readback identifies the same response, exact unknown model/publication effects,
one observed linked `stream_evidence` diagnostic, an unpublished turn, and the
operator's `allow_new_turn` decision. This receipt settles only the local fence;
it does not resume, fetch, authenticate or publish the old reply.
There is no boot retry, tool dispatch, effect settlement or answer replay.
The older `--stream` behavior described earlier remains available independently.

Inspect without a model, credential or stdin:

```console
python -m plaino.cli --state-status --durable-stream --state chat.sqlite3 --session-id notes
```

If a Python host submitted a prepared direct turn on this journal, a recorded
model answer without local publication still blocks chat. Serialize the host
and CLI, including inspection and reconciliation. Check the actual provider
outcome and local publication independently, then have the host call
`TurnRunner.reconcile(session_id, turn_id, evidence)` with those facts. The
receipt records caller evidence, not provider authentication. Only a completed
receipt for that turn with every effect observed changes durable status to
`reconciled`. Ordinary `--state-status` still reports `proposed`. A fresh prompt
uses published history and current project rules, not the unpublished exchange.

`--reconcile-turn` is for supported **streamed** turns only. For those turns,
after independently checking the provider's actual terminal outcome and that
the local answer is unpublished, prepare a UTF-8 JSON file (at most 64 KiB).
Copy the exact turn ID and **all unknown effect IDs in inspection order**:

```json
{
  "session_id": "notes",
  "turn_id": "TURN_ID_FROM_INSPECTION",
  "effect_ids": ["MODEL_EFFECT_ID", "PUBLICATION_EFFECT_ID"],
  "provider": {"status": "cancelled", "response_id": "ACTUAL_RESPONSE_ID", "readback_id": "CHECK_RECEIPT_ID"},
  "publication": {"status": "not_published"},
  "authority": {"actor": "YOUR_OPERATOR_ID", "decision": "allow_new_turn"}
}
```

`provider.status` must be `completed`, `failed`, `cancelled` or `incomplete`.
For `incomplete`, the retained evidence must end in the same observed
`response.incomplete` terminal and contain exactly one linked model request,
publication attempt and observed stream diagnostic; tool-bearing, published,
dropped or mismatched work is rejected. A local disconnect alone establishes
none of these. The response ID must match retained stream identity when
available. Missing, stale or mismatched evidence is rejected.
These fields are operator attestations: the CLI cannot authenticate provider
readback or the operator. Supply them only with sufficient evidence and authority.
Reconciliation supports durable streamed turns without tool effects; other
effect types need their owning public APIs. Do not put credentials in readback.

```console
python -m plaino.cli --state chat.sqlite3 --session-id notes --reconcile-turn TURN_ID_FROM_INSPECTION --reconciliation readback.json
```

This command needs no provider configuration, credential lookup or stdin. It
records reconciliation, prints updated statuses, and sends nothing. Partial
evidence stays intact; no answer is published. Inspect again after a write
failure. Only a subsequent deliberate chat invocation submits a new turn.

`examples/durable_chat.py` demonstrates installed public APIs with explicit
provider, project, session and state arguments. It previews by default; `--help`
and preview send nothing and do not create a turn store. Add `--send` for one
bounded request. The example deliberately leaves binding management to its
explicit caller arguments; use the CLI for persisted binding enforcement.

```console
python examples/durable_chat.py --help
python examples/durable_chat.py --model YOUR_MODEL --base-url https://api.openai.com/v1 --state example.sqlite3 --session-id notes --governing-state rules.sqlite3 --project-scope catalogue "Where do drafts go?"
```

## Discover and export saved conversations

List session identities in an existing TurnStore, then export one session's
original evidence without submitting another prompt:

```console
python -m plaino.cli --state chat.sqlite3 --list-sessions
python -m plaino.cli --state chat.sqlite3 --session-id "caf?" --export-transcript saved.jsonl
```

Both actions open the database read-only and require no model, base URL or
credential. They never read stdin or load the provider. Listing prints one UTF-8
JSON object, such as `{"session_ids": ["alpha", "caf?"]}`, in session insertion
order, without conversation bodies. An empty store prints `{"session_ids": []}`.
Export prints `{"session_id": "caf?", "records": 8}` after writing the file;
the count excludes the format header. It uses the selected `--session-id`
(default `chat`).

The exported file uses the versioned `plaino.transcript` JSONL format owned by
`plaino.transcript`, importable with `import_jsonl(path, limits=Limits(...))`.
It contains original messages followed by original events, preserving each
source's order, Unicode text, embedded line endings and effect identities.
Unresolved attempts remain unresolved in the database. Import yields inert
evidence; it does not resume chat, reconcile effects or adopt instructions.

Positive limits bound each operation. Listing defaults to `--max-sessions 1000`
and `--max-session-metadata-bytes 65536` (the sum of UTF-8 session ID bytes).
Export defaults to `--max-export-records 100000`, `--max-export-bytes 67108864`
and `--max-export-record-bytes 1048576`. Byte limits include JSONL framing;
the total and line limits also cover the header. Supply larger positive values
explicitly when needed. Limits belong only to their corresponding action.
Overflow fails without partial output or replacing an existing export.

These actions are mutually exclusive with each other and `--state-status`.
Prompts, streaming, instructions, governing/evidence configuration and
reconciliation options are rejected before file or stdin access. Missing or
incompatible databases, unknown sessions, invalid stored evidence, permission
errors and limit overflow exit nonzero with payload-free diagnostics. Export
validation/write failures preserve an existing destination. Exporting over the
source database (including an alias) is rejected. Successful export replaces an
existing destination atomically; protect the exported evidence as you would
the original conversation. A later stdout failure can occur after the file has
been written.

## Options and output

| Option | Meaning |
| --- | --- |
| `--model NAME` | Required for chat: explicit provider model. No fallback model. |
| `--base-url URL` | Required for chat: HTTP(S) API prefix. Credentials, query strings and fragments in URLs are rejected. |
| `--timeout SECONDS` | Positive finite transport timeout; default `60`. Passed to `ResponsesClient`, not a whole-session deadline. |
| `--max-prompt-bytes BYTES` | Positive integer UTF-8 byte limit per new prompt; default `1048576`. |
| `--stream` | Opt in to bounded assistant text previews; default is non-streaming. |
| `--durable-stream` | Use durable bounded streaming; requires `--state`. Also selects durable recovery inspection. |
| `--governing-state FILE` | Existing governing database; requires `--project-scope` and `--durable-stream`. |
| `--project-scope ID` | Explicit persisted project/session binding. |
| `--evidence PATH:START:END` | Repeat up to 64 explicit root-relative character ranges in governed durable chat. |
| `--evidence-root DIR` | Allowed root for selected evidence; required with `--evidence`. |
| `--evidence-archive FILE` | Existing archive containing explicitly selected originals; requires governed durable chat. |
| `--evidence-scope ID` | Explicit allowed archive scope; repeat up to 64 times. |
| `--archive-evidence JSON` | Exact scope/key/revision/role/start/end pin, at most 4,096 UTF-8 bytes; combined file/archive limit is 64 selections. |
| `--max-evidence-bytes BYTES` | Positive aggregate selected UTF-8 byte allowance per prompt; default `65536`. |
| `--max-evidence-source-bytes BYTES` | Positive whole-source byte limit per selected file; default `1048576`. |
| `--reconcile-turn ID` | Reconcile an identified streamed turn; requires `--state` and `--reconciliation`. |
| `--reconciliation FILE` | Identified readback and operator authority JSON; no new chat work. |
| `--api-key-env NAME` | Credential environment variable; default `OPENAI_API_KEY`. Its value is required and nonblank for chat unless `--anonymous` is selected. |
| `--anonymous` | Explicitly omit credential lookup and Authorization at the configured endpoint; mutually exclusive with `--api-key-env`. |
| `--state FILE` | Optional local `TurnStore` file. |
| `--state-status` | Inspect recovery metadata only; requires an existing `--state FILE`. |
| `--list-sessions` | List saved IDs only; requires an existing `--state FILE`. |
| `--max-sessions COUNT` | Positive inventory count limit; default `1000`; requires `--list-sessions`. |
| `--max-session-metadata-bytes BYTES` | Positive aggregate UTF-8 ID byte limit; default `65536`; requires `--list-sessions`. |
| `--export-transcript FILE` | Export original evidence for `--session-id`; requires an existing `--state FILE`. |
| `--max-export-records COUNT` | Positive evidence record limit; default `100000`; requires export. |
| `--max-export-bytes BYTES` | Positive total JSONL byte limit; default `67108864`; requires export. |
| `--max-export-record-bytes BYTES` | Positive JSONL line byte limit; default `1048576`; requires export. |
| `--session-id ID` | Conversation identity; default `chat`. |

Chat stdout contains completed assistant text, with a final newline for each turn.
Assistant refusal text is displayed too. Intermediate responses and tool
proposals are not replies. Diagnostics and terminal input prompts (`You> `)
go to stderr. Piped input has no prompts. By default this command uses atomic
`create` calls. With `--stream`, a composed streamed turn supplies the runner's
response. Neither mode prints provider telemetry. The command
registers no executable tools. Explicit evidence options acquire only selected
file ranges through `ScopedFiles`; chat provides no shell execution or file writes.
Applications needing tools should explicitly register handlers and use
`TurnRunner` directly.

| Exit code | Meaning |
| --- | --- |
| `0` | Successful saved-state inspection or transcript export (including empty or ambiguous recovery); all submitted prompts completed; a validated incomplete stream stopped chat; or EOF without input. |
| `1` | Input/output (including oversized prompts), component, state or turn failure. Interactive processing stops. |
| `2` | Invalid command arguments or missing/invalid credential configuration. |
| `130` | Interrupted by Ctrl-C. Remote completion can remain unknown. |

A failed non-streaming turn produces no reply on stdout. A failed stream may
have displayed partial text; that preview remains on stdout without a success
newline. Ctrl-C exits 130, and provider errors, disconnects, malformed events,
oversized streams and missing terminal responses exit 1. The diagnostic never
claims the preview is complete. Replies from earlier successful turns remain.
Failed validation, credential redaction, observation writes or publication also
prevent fallback text and the success newline. The renderer does not retry,
dispatch, reconcile or publish responses.
Output or state-close failures can occur after a turn was
published, and cannot undo it. The CLI does not automatically retry any failed
or ambiguous operation. Check the base URL, model, credential environment,
provider availability and local file permissions as appropriate. Provider
error bodies and exception strings are not printed because they may contain
credentials. There is no debug mode that dumps requests or headers.

In credential-backed mode the credential is passed only to the client transport. CLI inputs containing
that exact value are rejected before they reach the runner. Exact occurrences,
including a credential split across assistant text blocks or messages, echoed in a
successful provider response or structured provider failure
(`ResponsesProviderError.response` and `.event`) are replaced with `[redacted]`
before response text is joined for display or durable publication. These are
explicitly redacted observations. When redaction succeeds, provider failures
retain their exception type, status and error category and are never turned into
successful replies or automatically retried.

Redaction rejects a snapshot if distinct JSON member names would become the
same name, even when their values are equal. For example, a credential-bearing
name and an existing literal `[redacted]` name cannot both be retained under
`[redacted]`. This check covers nested objects, arrays and unknown extension
fields in direct responses, provider-failure response/event evidence and
completed or incomplete streamed terminal responses. Unique resulting names
retain their members and values with the usual credential replacement.
Caller-owned dictionaries stay unchanged; provider-failure fields are replaced
only after all applicable evidence passes admission.

A returned provider response is not yet locally admitted redacted evidence.
On a collision, the client boundary raises the payload-free local `ValueError`
`credential redaction would merge JSON members`, suppressing displayed provider
exception context and attaching no response or event evidence. The CLI exits 1
with its ordinary turn-failure diagnostic, stops reading further prompts and
does not retain a collapsed observation or publish the rejected response.
Earlier safe streaming previews may remain visible without a success newline.
With `--state`, the attempted model request remains unknown and earlier
published history stays unchanged. The existing caller-owned reconciliation
fence blocks another request or proposal, including from a later invocation.
Use `--state-status` to inspect recovery records; the CLI does not reconcile or
retry automatically.

Parser diagnostics retain option names and error categories without echoing
supplied values, including invalid explicit values for `--help` and `-h`.
Redaction preserves content types, block boundaries and unrelated metadata;
text offsets in provider annotations refer to the original provider text.
No credential or configuration file is created by the CLI. Saved conversations
do contain prompt and response content; select and protect their location
accordingly. This redaction does not detect transformed or encoded secrets.
In streaming mode, a suffix that could begin the credential is held until a
later delta resolves it. This bounded delay prevents a credential split across
deltas from reaching stdout. An unresolved suffix is discarded on failure.

## Component boundary and verification

`tests/test_cli_anonymous.py` covers deliberate credential-free selection and
unchanged credential-backed redaction in direct and streamed modes. Its isolated
installed-wheel scenario reopens one governed session, captures exact requests
and pinned archive provenance over loopback HTTP, independently reads SQLite,
and checks partial-stream recovery and the no-successor-request fence. Replies
are scripted protocol fixtures, not authorized live-provider calls or proof of
model instruction following.

The CLI calls these public module APIs:

```python
from plaino.responses import ResponsesClient
from plaino.session import TurnRunner
from plaino.tools import ToolRegistry
from plaino.store import TurnStore  # only with --state

client = ResponsesClient(base_url, api_key=credential, timeout=60)
tools = ToolRegistry()  # no implicit registrations
store = TurnStore(path)  # optional; CLI closes it on every exit path
store.create_session(session_id)  # on first use; existing primary key means continue
runner = TurnRunner(client, tools=tools, store=store)
if instructions is None:  # --instructions omitted
    runner.run(session_id, user_input, model=model)
else:  # supplied, including empty text
    runner.run(session_id, user_input, model=model, instructions=instructions)
```

The runner owns all progression and persistence. The CLI decorates the client's
`create(payload) -> dict` boundary to redact credentials and retain the last
response for presentation. It does not require a runner-specific result type.
Without `--stream`, only after `run` returns successfully does it display a completed Responses
`output` message containing assistant `output_text` or `refusal` content. A
remaining `function_call`, incomplete response or missing text is a failure.

With `--stream`, a client decorator implements the same `create(payload)`
boundary using `StreamingTurn(client, payload).run()`. It forwards original
provider events to the composition, then redacts accepted text for display and
the validated terminal response for the runner. The decorator tracks whether
any nonempty accepted text/refusal delta arrived during that invocation. After
successful `run`, presentation uses the retained sanitized completed response
only when that invocation had no such preview. Original events remain in the
composition's bounded in-memory evidence; they are not printed or passed into
runner-owned storage. The composition owns validation, telemetry, resource
budgets and stream closure. A successful result must have matching `status` and
`terminal_status` of `completed` or `incomplete`; a delta, parser sentinel or EOF
cannot substitute. Interrupts propagate after stream cleanup.

The runner retains ownership of history and terminal response persistence in
both modes. For an incomplete stream, the decorator raises an exception carrying
the validated response; the runner's documented failure-observation boundary
stores it and chains the exception. Only that specific stop is recognized as
an incomplete result. State failures still exit nonzero. Streamed previews and
telemetry are not independently persisted by this CLI adapter: after a crash or
failed stream the durable request attempt can remain unknown, and must be
reconciled before another saved turn. Durable partial-event retention belongs
to the streamed-evidence prerequisite, not to a second CLI journal.

Run the CLI checks from the checkout with `PYTHONPATH=src`:

```console
python -B -m pytest tests/test_cli.py -q -o pythonpath=src
python -m pytest tests/test_cli.py -q -k product
```

The first command includes subprocesses invoked as `python -m plaino.cli`
against a loopback HTTP server. The boundary harness is enabled only by the
tests, implements real HTTP and SQLite file I/O, and is labelled explicitly;
it does not prove product store transactions, recovery, or runner integration.
The `product` cases use the real component modules without injected
substitutes and verify direct chat, piped conversation, database reopen/history,
HTTP failure, and provider-declared failures that echo a fake credential.
Instruction cases assert complete direct and streamed POST bodies, per-prompt
process ownership, empty versus omitted text, and explicit replacement across
three processes over one session. Independent SQLite reads check proposal and
attempt evidence against published conversation text, session isolation and
the reopened unknown-attempt fence. Surrogate and credential admission checks
exercise payload-free diagnostics before state or provider work.
Prompt admission cases check exact UTF-8 limits, first and later overflows,
long unterminated pipes, and inherited stdin file positions. A controlled raw
reader beneath real buffering and decoding also rejects acquisition past the
admission frontier; malformed bytes after overflow must remain unread.
They also check fragmented credential redaction before successful publication,
including reopened messages, events and raw SQLite bytes.
Collision cases cover both member orders, equal and unequal values, nested
extension fields and atomic provider-failure field replacement. Real direct and
streamed subprocess cases independently inspect SQLite turns, effects, events
and messages for absent observations/publications, preserved prior history and
the later recovery fence. Noncolliding metadata cases assert every retained
member and exact Unicode values after publication in both modes.
The provider-failure cases continue an explicitly initialized session and reopen
the real store to inspect observations, publications and database bytes after
child exit.
Streaming cases additionally exercise a real fixture Responses SSE endpoint,
ordered UTF-8 output, split credential echoes, interactive flushing before the
terminal is released, piped history, SQLite reopen, incomplete observation,
Ctrl-C with peer socket closure, malformed and oversized streams, disconnects,
provider failures and missing terminal responses. Credential echoes exercise
original per-event, cumulative raw and selected-output admission budgets, with
reopened SQLite checks for absent publication and credential bytes.
Terminal-only cases check text/refusal ordering across messages, supplementary
and combining Unicode, empty deltas and done events, per-prompt reset and
reopened request history. Real SQLite triggers reject observation and
publication independently; exact process output, SQL readback, recovery status
and counted requests establish that unpublished terminal answers stay hidden.
A wheel is installed into a
temporary target and invoked outside the checkout with isolated Python and site
packages disabled, in both modes. Nothing is installed into the shared dependency
environment.

Durable composition cases additionally exercise a correction during a piped
conversation, separate process/session reentry, immutable bindings, exact wire
requests and SQLite rows, partial-event retention, unchanged recovery fences,
rejection of missing authority or wrong effect/response identities, and explicit
reconciliation followed by a new deliberate turn. Reopened proposals assert the
original governing revision and provenance for completed, partial and reconciled
turns. Escaped credentials in governing text and credentials in source keys or
revisions are rejected before requests or durable evidence rows, including on
reopen. Both `function_call` and `custom_tool_call` proposals stop publication and
successor requests. Request/effect counts exclude
duplicate submission or hidden tool dispatch. An isolated installed-wheel check
executes the public-API example's help, preview and explicit send outside the
checkout. These fixture-provider assertions establish protocol behavior, not
real-model competence or authenticated readback.

File-evidence cases use real temporary UTF-8 files, loopback Responses SSE and
SQLite reopen. They check complete wire envelopes, full-source hashes, exact
character ranges and retained origins across piped prompts, file changes and
corrected-rule reentry. A controlled edit between real inspection and reading
rejects the stale revision while preserving prior durable rows. Invalid paths,
ranges, encoding, whole-source and aggregate selected-byte limits produce no new
requests or turn evidence. A constrained real preparation budget omits optional
evidence whole while retaining current rules and conversation. Help/EOF and
unselected invalid files cause no acquisition.

The checks explicitly report missing prerequisites as skipped. Those skips are
pending required integration checks, not passed acceptance. No live provider
compatibility or provider-side cancellation is claimed by the loopback tests.
