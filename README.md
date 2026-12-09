# plainO

plainO is a standalone atomic conversational harness. Its product contract covers
scoped context, original evidence versus current instructions, Responses API model
turns and streaming telemetry, explicit tool dispatch, transactional effect
proposals and published outcomes with recovery, and direct ordinary chat. APIs are
neutral and self-contained; no agent society or external runtime is required.

The current package provides **pure scoped-context selection and assembly**: keep
original evidence separate from current instructions, select an exact old passage,
preserve roles and provenance, and enforce explicit text-size limits. Independent
scopes and batches inherit no conversation history. Responses API turns, tool
dispatch, transactional effects, recovery and chat presentation are not implemented.

## Try the context example

Requires Python 3.11 or newer. From this repository in PowerShell, install into a
local environment:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install hatchling==1.32.4 pytest==9.1.1
.venv/Scripts/python -m pip install --no-build-isolation --no-deps .
.venv/Scripts/python examples/context.py
```

On POSIX systems use `.venv/bin/python` in place of `.venv/Scripts/python`.
The example prints the current offline instruction, one selected old label-storage
passage and a question, followed by an independent batch. A rejected brainstorm
stays out of the assembled context. No model calls or file reads occur.

See [scoped-context semantics](docs/context.md) and
[the example source](examples/context.py) for the API, provenance, bounds and
explicit failure behavior. The package has no runtime dependencies. Persistence,
Responses API connections, tool execution, transactional recovery and chat
presentation remain future implementation work.

## Verify and build

Using the same environment:

```powershell
.venv/Scripts/python -m pytest tests/test_context.py tests/test_package.py -q
.venv/Scripts/python -m pip wheel --no-index --no-build-isolation --no-deps --wheel-dir dist .
```

The package tests build source and wheel archives, check their contents and
install the wheel into a fresh environment. They run the context example outside
the source import path. These checks are offline after installing the pinned
build/test tools.

The wheel includes Python modules under `src/plaino`, JSON definitions under
`src/plaino/graphs`, and HTML/CSS/JavaScript assets under `src/plaino/web` when
present. The source archive also includes Python examples, Markdown guides in
`docs`, tests, root license/notice files and `.gitignore` build metadata. Hidden
data, private/conversation directories, caches and unrelated file types are
excluded. Keep private data out of product source files; packaging filters do not
redact their contents.

Developer guidance: [architecture](docs/architecture.md),
[project instructions](AGENTS.md), and [philosophy](docs/engineering/philosophy.md).
