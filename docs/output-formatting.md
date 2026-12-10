# Readable event output

Use `plaino.formatting.format_events` to preview supplied event evidence as
readable messages, raw serialized text, or defensive AsciiDoc text. Each output
occurrence maps back to its original reference, including origin, source, turn
and source-local sequence when supplied. The caller retains the originals.

The formatter is available in the installable `plaino` Python package and works
standalone. Node/composition registration, graph execution, provider adapters and
rich browser rendering are not implemented. This module defines a small view
input, not a graph, provider, result or history protocol. It has no runtime
dependencies outside the Python standard library and performs no I/O, tool
execution, context insertion or persistence.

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
event limit. Pass the same iterator again to consume another batch; input indices
restart per call. Unconsumed tail references cannot be reported. Iterator errors
propagate without retries or a success-shaped partial result. The caller owns
blocking iterators, source access and cancellation; these budgets cannot bound
time spent inside an arbitrary iterator.

Body traversal reads the original string one code point at a time, stopping at
`max_event_chars`, the end of the body, or the first escaped token that cannot
fit the remaining output budget. It does not copy an unused capped source
prefix, normalize bodies, encode whole bodies or validate uninspected tails.
Traversal and per-character escaping use at most 64 KiB of live scratch,
independent of body length and the configured source cap.

That scratch bound excludes caller-owned input strings/source storage and the
actual output buffers and mappings. Output storage grows with the produced view
under `max_chars`; mapping storage grows with consumed events under `max_events`.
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
```

Tests use independent expected text and spans, interleaved sources/turns, repeated
events, partial/unknown input, Unicode, malicious markup, invalid boundaries,
iterator failure, explicit truncation and bounded stream consumption. These are
local callable tests; they establish neither actual provider pairing nor rich
browser rendering.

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
