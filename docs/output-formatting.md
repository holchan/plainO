# Readable event output

Use `plaino.formatting.format_events` to preview supplied event evidence as
readable messages, raw serialized text, or defensive AsciiDoc text. Each output
occurrence maps back to its original reference, including origin, source, turn
and source-local sequence when supplied. The caller retains the originals.

The formatter is available in the installable `plaino` Python package and works
standalone. Node/composition registration, graph execution, provider adapters and
rich browser rendering are not implemented. This module defines a small view
input, not a graph, provider, result or history protocol. It has no runtime
dependencies outside the Python standard library. It performs no provider I/O,
tool execution, context insertion or persistence; acquiring, pulling and closing
a caller-supplied reader can perform that reader's own I/O.

## Install and try

Requires Python 3.11 or newer. From the repository root in PowerShell, create an
environment, install the pinned build/test tools, then build and install a wheel:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install hatchling==1.32.4 pytest==9.1.1
.venv/Scripts/python -m pip wheel --no-index --no-build-isolation --no-deps --wheel-dir dist .
.venv/Scripts/python -m pip install --no-index --no-deps dist/plaino-0.1.0-py3-none-any.whl
.venv/Scripts/python -I
```

On POSIX systems use `.venv/bin/python` in place of `.venv/Scripts/python`.
The installed formatter needs neither a source-path override nor another project
installation. `-I` starts Python without adding the working directory to its
import path. Import the formatter from `plaino.formatting` as shown below.

In that Python session, format a supplied tool observation:

```python
from plaino.formatting import FormatEvent, SourceRef, format_events

event = FormatEvent(
    reference=SourceRef("tool/search", "invocation/9/result", "turn-3", 7),
    kind="tool",
    text="Found 2 reports.",
    complete=True,
    raw='{"count":2}',
    raw_format="json",
)
readable = format_events([event])
print(readable.text)
# Tool observation:
# Found 2 reports.
assert readable.mappings[0].reference == event.reference
raw = format_events([event], view="raw")
print(raw.text)
# Raw JSON (unvalidated) / Tool observation:
# {"count":2}
assert raw.mappings[0].reference == event.reference
```

`raw.text` contains a `Raw JSON (unvalidated) / Tool observation:` label followed
by the supplied `{"count":2}` text. JSON is never parsed, reserialized, evaluated
or declared valid. A raw transcript with labels is not a JSON document. Malformed
or partial JSON remains inspectable with the original reference.

## Selection and provenance

`FormatEvent` separates `kind`, selected readable `text`, the optional original
serialized `raw` string and the observed `complete` flag. The caller must map its
actual event semantics deliberately; completion is not inferred from text, kind,
timestamps or sequence numbers. The formatter cannot verify source authenticity
or whether the selected text faithfully represents its source.

| View | Selection | Output |
| --- | --- | --- |
| `messages` (default) | Completed `assistant`, `user`, `instruction`, `tool` events with `text` | Plain text with distinct role labels |
| `raw` | Any event with `raw`, including incomplete and unknown kinds | Labeled raw text/JSON with explicit unknown/incomplete flags |
| `asciidoc` | Same selection as `messages` | Generated section headings and escaped text |

Use `kinds=frozenset({"assistant", "tool"})` for explicit filtering; an empty
frozenset excludes everything. Unknown kinds are omitted from readable views
rather than relabeled as messages. Missing content (`None`) is distinct from an
empty string. `complete` defaults to false, so a missing completion fact does not
silently become a completed message.

Input order is preserved. Sequence numbers stay local to their references;
there is no timestamp sorting, total-order inference, merging of partial
messages, or duplicate suppression. Identical events remain separate occurrences
identified by their zero-based input indices within this call. Supply a completed
snapshot explicitly when one exists; this leaf does not assemble streaming deltas.

Always consume the full `FormattedOutput`, including `mappings` and
`input_exhausted`, when reporting coverage. Each `EventMapping` retains the exact
reference, kind and completion flag and has half-open Python string offsets
`[start:end]` into the returned text. A shown span includes its generated label
and excludes the preceding inter-event separator. It maps a whole derived event,
not individual characters. Reference strings are opaque locators, never interpreted
as paths. Reference and kind strings are retained exactly in mappings, never
interpolated into display text. Missing turn/sequence values stay `None`.

`SourceRef` stores `origin`, `source` and any supplied `turn` as plain strings.
Equality and hashing use their literal Unicode spelling, even if the host uses
case-insensitive string subclasses. Choose a distinct origin for each evidence
stream and retain the originals under those references. For example, `CI` and
`ci` remain separate keys even when the provider repeats the same response ID,
event path and sequence. `input_index` distinguishes repeated occurrences only
within one formatting call; separate single-event pages each start at zero.

`SourceRef.origin`, `source`, a supplied `turn`, and `FormatEvent.kind` must be
nonempty strings of at most 512 Python code points containing only Unicode
scalar values. Lone high/low surrogates and adjacent Python surrogate code units
are rejected at construction with a fixed field-category `ValueError`, without
payload-bearing exception chains. Supplementary characters, combining sequences,
scalar controls and literal backslash-u text are retained unchanged: labels are
never repaired, normalized or dropped to accept invalid evidence. The `kinds`
filter applies the same scalar requirement before opening the events iterator;
invalid selection raises the fixed `kinds must be ...` error. Valid unknown kind
names keep the unsupported/filtered behavior described above.

Omitted events have an empty span at the current output position and an explicit
`omission`: `filtered`, `unsupported_kind`, `incomplete`, `missing_text`,
`missing_raw`, or `output_limit`. There is no silent fallback from missing raw
evidence to readable text. An output containing only the text may hide these
omissions; it must not be presented as a complete archive.

## Trace a preview selection

Pass `trace_ranges=True` when formatting to resolve a nonempty selection in
`preview.text` back to one supplied body. The same visible characters can have
different origins: a tab expands to six characters, while a literal backslash
followed by `u0009` is already six characters.

```python
from plaino.formatting import FormatEvent, SourceRef, format_events

body = "A\tB\\u0009C"
reply = FormatEvent(SourceRef("request-7", "reply", "turn-2", 2), "assistant", body, True)
preview = format_events([reply], trace_ranges=True)
assert preview.text[12:18] == preview.text[19:25] == r"\u0009"
tab = preview.source_range(12, 18)
literal = preview.source_range(19, 25)
assert (tab.input_index, tab.reference, tab.field) == (0, reply.reference, "text")
assert (tab.start, tab.end, body[tab.start:tab.end]) == (1, 2, "\t")
assert (literal.start, literal.end, body[literal.start:literal.end]) == (3, 9, r"\u0009")
```

Both coordinate pairs are half-open Python string offsets, not bytes, graphemes
or positions in rendered HTML. The frozen `SourceRange` identifies the original
occurrence by `input_index` even when references repeat. Its `field` is `text`
for messages and AsciiDoc, or `raw` for raw output (the supplied serialization,
not a decoded JSON value). Keep the exact inputs to slice them yourself. The
trace neither stores the original body nor fetches or authenticates evidence.

For example, `preview.source_range(12, 17)` raises `ValueError`: select the
whole tab escape instead. Each control escape, AsciiDoc character reference or
generated hard break is indivisible. Labels, separators, cross-event selections,
empty, reversed or out-of-bounds ranges and untraced lookups also raise
`ValueError`. Non-integer offsets, including booleans, raise `TypeError`.
Omitted events and truncated tails have no selectable characters.

After interruption, a host can pass events adapted from retained evidence to
the same formatter. A delta stays incomplete in the messages view. Looking up
a range does not select context, reconcile an effect or resend a request.

## Resume inside one saved event

An exhausted reader can still have returned a truncated preview. Keep the
original `FormatEvent` and use `format_event_page` to read one occurrence at a
time, without slicing the body or changing its reference:

```python
from plaino.formatting import FormatEvent, FormatLimits, SourceRef, format_event_page

reply = FormatEvent(SourceRef("archive", "reply"), "assistant", "A\t3.14", True)
limits = FormatLimits(max_chars=18)
first = format_event_page(reply, limits=limits)
assert first.output.text == "Assistant:\nA\\u0009"
assert (first.source.start, first.source.end, first.next_start) == (0, 2, 2)
last = format_event_page(reply, start=first.next_start, limits=limits)
assert last.output.text == "Assistant:\n3.14" and last.status == "end"
digit = last.output.source_range(14, 15)
assert (digit.field, digit.start, digit.end) == ("text", 5, 6)
```

`EventPage.output` is always traced. Its single mapping retains the role,
completion, changes and omission reason. `source` is a `SourceRange` over the
original `text` or `raw` field; each call has input index zero. Selections use
page-local output coordinates and resolve to absolute source offsets. The host
must keep the same immutable occurrence and view across calls, even when
references repeat. An offset is neither evidence identity nor permission.

Use `status`, not `output.input_exhausted`, to decide what to do next:

- `more`: pass `next_start` to continue at the first unrendered code point.
- `end`: no suffix remains. Present empty strings and `start == len(body)`
  produce just the label when it fits.
- `omitted`: the view disallows the event or the selected field is absent.
  Check `output.mappings[0].omission`. A partial delta stays out of messages.
- `blocked`: the full label or the next whole unit cannot fit. Increase the
  limiting budget before retrying the same start. For example, at `start=1`
  above, 16 output characters fit the label but fall one short of the tab
  escape. The result contains only the label and covers `[1,1)`.

Only `more` supplies a `next_start`; otherwise it is `None`. `start` must be an
integer (not a boolean) from zero through the field length, or zero for an
absent field. `max_event_chars` counts original code points from that offset.
Every page charges the full label and escaped text to `max_chars`, including
the incomplete marker on every raw diagnostic page. Cancellation stops local
rendering without returning a partial page.

For a saved stream, open `TurnStore(path, read_only=True)` and bound acquisition
separately with `recovery_page`. Use `adapt_response_events` on the retained
`raw_evidence` with the observation's response ID, model effect ID as origin
and original turn ID. For an unresolved request use the linked `stream_evidence`
observation, not a new provider request. With `view="raw"` the offsets refer to
the supplied serialization, not its decoded delta. Paging does not bound initial
record acquisition or adaptation, fetch a provider tail, publish a message or
settle an attempted effect.

## Text safety and limits

Plain/raw output is text for a text widget, not HTML. Use a text API such as DOM
`textContent`; interpolating it into HTML would be unsafe. Readable `text` and
original serialized `raw` bodies may contain surrogate code units, including
adjacent pairs; the scalar restriction applies to retained labels only. In body
views, C0/C1 controls except line feed, all surrogate code units and bidi controls
are replaced with visible `\uNNNN` escapes. This includes tabs, carriage returns
and terminal escape bytes.
Ordinary Unicode, combining marks and emoji joiners remain intact. Mappings flag
this transformation as `controls_escaped`; the originals are unchanged.
The complete derived `FormattedOutput`, including mapping metadata, can be
serialized with `json.dumps(dataclasses.asdict(result), ensure_ascii=False,
allow_nan=False).encode("utf-8", errors="strict")`. This does not require original
bodies to be Unicode-scalar documents or make `raw_format="json"` validated JSON.

AsciiDoc output encodes all caller-supplied punctuation and spaces as decimal
character references and emits its own hard line breaks. Thus supplied includes,
attributes, links, passthroughs, block delimiters and HTML do not become source
markup. Existing entities are escaped too. Mappings flag `asciidoc_escaped`.
This is conservative text generation, not rich rendering or browser qualification.
A future renderer owns its parser configuration and security policy; do not
decode entities and then reparse the result as markup. Source text is never
interpreted as commands or tool requests.

`FormatLimits` defaults to 1,000 events, 100,000 output code points and 10,000
input code points per selected event body. `max_chars` includes labels and
separators after escaping. `max_event_chars` limits the source prefix inspected;
it also applies to raw bodies. Zero character budgets are allowed. Labels and
individual control escapes/character references are never split to fit. Shown
prefixes carry a `truncated` change; later events that cannot fit a label carry
`output_limit`. Truncation has no in-band ellipsis; inspect mappings. Limits count
code points, so they may split a grapheme cluster and do not bound UTF-8 bytes.

At most `max_events` are pulled, including filtered/omitted events. There is no
hidden lookahead. `input_exhausted=True` means iteration actually ended;
`False` means the tail is unknown, even if the input length happens to equal the
event limit. With the default borrowed ownership, pass the same iterator again
to consume another batch; input indices restart per call. Unconsumed tail
references cannot be reported. Iterator errors
propagate without retries or a success-shaped partial result. The caller owns
blocking iterators and source access; these budgets cannot bound time spent
inside an arbitrary iterator. Optional cooperative cancellation is described below.

## Reader ownership

`format_events(..., manage_iterator=False)` borrows its iterator by default and
does not call its `close`. Use keyword-only `manage_iterator=True` when a host
deliberately transfers ownership of a resource-backed preview reader for this
call. The option requires an actual `bool`; invalid options fail before
`iter(events)` is called. Constructing inputs alone does not acquire a reader,
submit work, dispatch tools, adopt instructions or mutate original evidence.

For example, given an existing UTF-8 archive containing one message per line:

```python
from plaino.formatting import FormatLimits

def archive_events(path):
    with path.open(encoding="utf-8") as reader:
        for sequence, line in enumerate(reader):
            yield FormatEvent(
                SourceRef("archive", path.name, sequence=sequence),
                "assistant", line.rstrip("\n"), complete=True,
            )

stream = archive_events(path)  # path is a caller-selected pathlib.Path.
preview = format_events(
    stream, limits=FormatLimits(max_events=1), manage_iterator=True,
)
# The generator's opened file is closed before preview is returned.
# No second event was pulled. Closing does not establish input exhaustion.
assert preview.input_exhausted is False
```

Managed mode calls `iter(events)` exactly once, then calls `close()` once on
that acquired iterator if available, after a bounded result, observed exhaustion,
malformed event or iteration failure. It never closes a distinct source iterable;
failed acquisition transfers no ownership. Iterators without `close` remain
supported. Selection, budgets, provenance and mapping offsets are unchanged.
Closing never drains the tail or implies `input_exhausted=True`: only observing
`StopIteration` while pulling events establishes exhaustion.

Cleanup must finish synchronously. A cleanup failure prevents a successful
preview. If formatting/iteration and cleanup both fail, the exact original
exception propagates with the cleanup exception as its explicit `__cause__`.
Awaitable or iterator results from `close` raise `TypeError`; they are never
advanced, awaited or scheduled. Fresh native coroutine/generator return objects
are closed without executing their bodies. Disposing those objects does not run
deferred cleanup or prove the underlying reader released resources. Custom
awaitables, async generators, already-started deferred work, and external
resources remain the host's responsibility; adapt them to a synchronous close
before transferring ownership. Managed mode supplies no asynchronous cleanup,
external cancellation or remote-quiescence guarantee.

## Stop a local preview

Pass keyword-only `cancellation=None` (the default) or an existing
`plaino.cancellation.CancellationToken`. Other values raise `TypeError` before
acquiring events. Omission, `None` and an active token preserve selection, literal
output, mappings, limits and exhaustion semantics.

```python
from plaino.cancellation import CancellationRequested, CancellationToken

cancel = CancellationToken(turn_id="archive-preview")
# A host action may call cancel.request("preview dismissed") while formatting.
try:
    preview = format_events(
        archive_events(path), manage_iterator=True, cancellation=cancel,
    )
except CancellationRequested as stopped:
    assert stopped.turn_id == "archive-preview"
    # No prefix or completed FormattedOutput was returned.
```

An already requested token raises `CancellationRequested` with its exact reason
and `turn_id` before `iter(events)`, even with zero character budgets. Checkpoints
run before and after acquisition, before and after each pull (including observed
exhaustion), between body-rendering units of at most 4,096 original code points,
at the end of body rendering, after owned cleanup and immediately before return.
Control escapes and AsciiDoc entities remain indivisible. A request observed
during acquisition, a pull, exhaustion or cleanup prevents a completed preview
and any further pull. On normal exhaustion, a generator's return value is not
attached to the cancellation exception or printed in its traceback.
Cancellation is cooperative: it cannot interrupt a blocked
reader call, and a request racing after the last checkpoint cannot be fenced by
this local API.

Reader ownership stays explicit. Managed calls synchronously close only their
acquired reader once before raising; failed acquisition closes nothing. Borrowed
calls neither close nor advance their reader after observing cancellation. The
host may explicitly resume that reader, for example without passing the requested
token. An event already yielded when cancellation arrives has been consumed even
though no preview was returned. Original evidence and source references remain
caller-owned and unchanged.

A cleanup failure accompanying observed cancellation is retained as the explicit
`__cause__` of `CancellationRequested`. If iteration or formatting already failed,
that exact exception remains primary, with a cleanup failure as its cause; a later
request during cleanup does not replace it. Deferred cleanup is still rejected
without running it. The formatter never marks the token stopped or unknown,
closes the token, contacts a provider or reconciles effects. The host owns token
lifetime and any subsequent stop observations; this capability stops only local
preview consumption and escaping.

## Traversal and validation

Body traversal reads the original string one code point at a time, stopping at
`max_event_chars`, the end of the body, or the first escaped token that cannot
fit the remaining output budget. It does not copy an unused capped source
prefix, normalize bodies, encode whole bodies or validate uninspected tails.
Traversal and per-character escaping use at most 64 KiB of live scratch,
independent of body length and the configured source cap.

That scratch bound excludes caller-owned input strings/source storage and the
actual output buffers and mappings. Output storage grows with the produced view
under `max_chars`; mapping storage grows with consumed events under `max_events`.
Opt-in tracing records body boundaries during that same pass, using additional
storage bounded by displayed characters plus admitted events. It does not
change reader ownership, cancellation checkpoints or exhaustion reporting.
Large configured budgets permit large outputs and mapping collections; they do
not reserve those amounts in advance. Reference/kind fields are limited to 512
code points; selection accepts at most 32 kind names. Caller iterator execution
and its allocations remain the caller's responsibility. These are formatter
bounds, not total-process memory or latency guarantees.

Invalid types, malformed references, unsupported view/raw format names and invalid
limits raise `TypeError` or `ValueError`. Fix the adaptation or configuration and
retry explicitly. No arbitrary payload is included in these validation errors.
Sanitization is not secret redaction: the caller owns authorization, sensitivity
and omission policy, including access to original references.

## Verification

From the repository root, using the installed environment above:

```powershell
.venv/Scripts/python -m pytest tests/test_formatting.py tests/test_context.py tests/test_package.py -q
.venv/Scripts/python -m pytest tests/test_formatting.py tests/test_event_output.py tests/test_streaming_turn.py -q -o pythonpath=src
.venv/Scripts/python -B -m pytest -q -s -W error tests/test_saved_event_pages.py -o pythonpath=src
```

Tests use independent expected text and spans, interleaved sources/turns, repeated
events, partial/unknown input, Unicode, malicious markup, invalid boundaries,
iterator failure, explicit truncation and bounded stream consumption. The
installed restart test uses a wheel outside the checkout, two scripted local
SSE replies and a fresh Python host. It checks the two ranges, unchanged SQLite
rows and blocked reentry without a third request. These checks do not establish
live provider compatibility or rich browser rendering.

Reader ownership tests retain real-file-backed generators and check handle
closure before return, exact preview text/mappings, pull counts, borrowed
resumability, observed exhaustion, acquisition/cleanup failures and rejection of
deferred cleanup without running its body. Run these focused checks with
`python -B -m pytest tests/test_formatting.py -q -o pythonpath=src`.
Cancellation checks use real temporary UTF-8 evidence and deterministic reader,
body and cleanup triggers, including explicit borrowed resumption and independent
file-handle/byte readback. They establish local behavior, not live-provider
compatibility or remote cancellation.

Unicode checks cover constructor/filter admission, exact retained mappings and
duplicate spans across all views, and strict UTF-8 serialization of derived
results with visibly escaped surrogate bodies. Event-output and streaming tests
exercise compatibility consumers of the formatter.

Isolated Python processes measure additional `tracemalloc` allocation through
the public formatter after imports, original strings and inputs are allocated.
They require peaks below 512 KiB for header-only previews of 2,000,001
supplementary characters capped at 2,000,000, and for tiny nonempty previews of
large ASCII bodies. Exact text and complete mappings are checked alongside the
allocation boundary; this threshold includes output/mapping allocations and
does not measure total process memory.

Package checks build wheel and source archives, verify their contents and install
the wheel into a fresh environment. Formatting checks exercise the standalone
callable. Supplying events, retaining originals and displaying the returned text
remain the caller's responsibilities.
