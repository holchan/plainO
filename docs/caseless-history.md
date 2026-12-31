# Quote a phrase without remembering its capitalization

Use `CaselessOccurrenceIndex` when you want just the matching words from an
archived revision. It is an opt-in [retrieval provider](retrieval.md), not a
change to exact `LiteralIndex`, lexical paragraph ranking or live file search.

Run this with plainO installed, or with `src` on `PYTHONPATH`. It uses a
temporary archive and prints a selection without submitting a prompt.

```python
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from plaino.caseless_history import CaselessOccurrenceIndex
from plaino.context import Record, Source
from plaino.evidence_store import EvidenceStore
from plaino.governing_state import GoverningStore
from plaino.memory_context import MemoryContext
from plaino.retrieval import RetrievalLimits, RetrievalQuery

with TemporaryDirectory() as directory:
    root = Path(directory)
    archive = EvidenceStore(root / "history.sqlite", allowed_scopes=("old",))
    source = Source("old", "notes", "r1", "user")
    archive.archive([
        Record(Source("old", "notes", "R1", "user"), "Python 3.13 for docs."),
        Record(source, "Release note: PYTHON 3.13 was tested. More details follow."),
    ])
    memory = MemoryContext(GoverningStore(root / "rules.sqlite"), archive)
    limits = RetrievalLimits(max_records=2, max_archive_bytes=512, max_candidates=1,
                             max_results=1, max_context_bytes=11)
    query = RetrievalQuery("Python 3.13", ("old",), "pinned", limits, (source,),
                           allowed_roles=("user",))
    index = CaselessOccurrenceIndex()
    index.rebuild(memory.records(query), limits=limits)
    result = memory.acquire_pinned(query, index).result
    quote, = result.passages
    print(quote.text, quote.start, quote.end, result.metrics.context_bytes)
    print(json.dumps({**asdict(quote.source), "start": quote.start, "end": quote.end}))
```

Expect `PYTHON 3.13 14 25 11`, then the pin JSON. With 10 context bytes the
whole occurrence is omitted: check `result.metrics.context_omissions` before
unpacking an empty result. For a persistent archive, pass the JSON as one
`--archive-evidence` argument with `--evidence-archive history.sqlite` and
`--evidence-scope old` on a governed durable CLI prompt. Use the same archive;
the temporary one above disappears on exit. The quote is evidence, not a
decision. Later prompts do not automatically select it again.

## Matching and limits

- `search` requires a nonblank literal phrase. It compares Python Unicode
  `str.casefold()` values, not regexes, tokens or normalized text. Spaces,
  punctuation and line breaks matter. Matches may overlap, occur inside a word
  or span lines within one record, but never join records.
- Both ends must be original Unicode scalar boundaries, not necessarily
  grapheme boundaries. `STRASSE` finds `Straße` at `[0, 6)` (seven UTF-8
  bytes), but `s` cannot select half of `ß`. Precomposed `é` and `e` followed
  by a combining acute accent are not interchangeable. There is no locale
  tailoring, accent stripping or fuzzy matching.
- Rebuild explicitly from bounded originals. The in-memory index stores folded
  text and the positions inside expansions. A failed rebuild leaves the last
  successful index intact. Rebuild uses literal labels for duplicate detection
  and source ordering, so `R1` and `r1` can coexist in one reusable index.
  Only the phrase folds:
  scope, key, revision and role match their literal Unicode values before the
  candidate limit, even if a host string subclass compares or displays them
  differently. A pin for `r1` cannot spend its one candidate on `R1`. If only
  `R1` is indexed, the search returns no match rather than falling back or
  rebuilding. `current` needs caller-supplied heads, not an
  inferred latest revision. All matches score 1 in source then range order.
- Use `retrieve` or `acquire_pinned` to validate claims against originals. The
  SHA-256 covers the entire original UTF-8 body. Offsets are half-open Python
  character positions; the context budget charges the selected original bytes.
  If claims are stale, inspect the originals and rebuild explicitly.
