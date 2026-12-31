"""Native direct submission recovery through installed hosts and real journals."""

from contextlib import closing
from concurrent.futures import Future
from dataclasses import make_dataclass, replace
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Thread

import pytest

from plaino.direct_readback import inspect_direct_lookup, retain_direct_lookup
from plaino.providers import (FixtureProvider, ProviderCapabilities, ProviderOutcomeUnknown,
                               SnapshotLimits, UnsupportedCapability)
from plaino.responses import ResponsesProtocolError
from plaino.session import TurnError, TurnRunner
from plaino.store import TurnStore

@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    workspace = tmp_path_factory.mktemp("direct-wheel")
    target = workspace / "site"
    assert not workspace.resolve().is_relative_to(root)
    def pip(command, *args):
        subprocess.run([sys.executable, "-I", "-B", "-W", "error", "-m", "pip", command,
                        "--no-cache-dir", "--no-index", "--no-deps", *args],
                       cwd=workspace, check=True, timeout=120)
    pip("wheel", "--no-build-isolation", "--wheel-dir", workspace, root)
    wheel, = workspace.glob("*.whl")
    pip("install", "--target", target, wheel)
    return target

@pytest.fixture
def native(tmp_path, installed):
    requests = []
    reply = {"turn": "native-42", "state": "done", "segments": []}
    class Handler(BaseHTTPRequestHandler):
        def respond(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.respond({**reply, "state": "unknown", "private": "never-journal-this"})
        def do_GET(self):
            requests.append((self.path, None))
            self.respond(reply)
    def run(script, *args, expected=0, optimized=False):
        assert not tmp_path.resolve().is_relative_to(Path(__file__).resolve().parents[1])
        process = subprocess.run([
            sys.executable, *(["-O"] if optimized else []), "-I", "-S", "-B", "-W", "error", "-c", HOST + script,
            installed, f"http://127.0.0.1:{server.server_port}", *args,
        ], cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert process.returncode == expected, process.stdout + process.stderr
        assert not process.stderr
        return process.stdout.strip()
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield run, requests, reply
        finally:
            server.shutdown()
            thread.join()

HOST = r'''
import json, sys
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
from urllib.parse import quote
sys.path.insert(0, sys.argv[1])
import plaino.direct_readback as direct
from plaino.providers import FixtureProvider, ProviderCapabilities, ProviderOutcomeUnknown
from plaino.responses import ResponsesProtocolError
from plaino.session import TurnError, TurnRunner
from plaino.store import TurnStore
assert Path(direct.__file__).resolve().is_relative_to(Path(sys.argv[1]))
class Native:
    def request(self, route, data=None):
        with build_opener(ProxyHandler({})).open(sys.argv[2] + route, data, timeout=5) as response:
            return json.load(response)
    def submit(self, payload):
        return self.request("/native/submit", json.dumps(payload).encode())
    def inspect(self, identity):
        return self.request("/native/inspect/" + quote(identity, safe=""))
provider = FixtureProvider(Native(), capabilities=ProviderCapabilities(
    message_roles={"user", "assistant"}, outcome_inspection=True))
limits = dict(limit=1, max_effects=2, max_bytes=8192)
def locate(store):
    row, = store.unobserved_page(limit=1, max_metadata_bytes=2048)["rows"]
    assert row["call_id"] == row["turn_id"] + ":model:0"
    return dict(session_id=row["session_id"], effect_id=row["effect_id"], turn_id=row["turn_id"],
                after_id=row["turn_position"]-1, upper_id=row["turn_position"], **limits)
'''

WRITER = r'''
from contextlib import closing
import os, sqlite3
class InterruptedStore(TurnStore):
    def record_observation(self, turn_id, effect_id, result):
        assert result["type"] == "direct_lookup_recorded"
        os._exit(73)
with TurnStore("native.sqlite") as store:
    store.create_session("release")
    try:
        TurnRunner(provider, store=store).run("release", "Question", model="example")
    except TurnError as failure:
        assert isinstance(failure.__cause__, ProviderOutcomeUnknown)
        options = locate(store)
        assert options.pop("turn_id") == failure.result.turn_id
        if sys.argv[3:]:
            with closing(sqlite3.connect("native.sqlite")) as source, closing(sqlite3.connect("torn.sqlite")) as copy:
                source.backup(copy)
        direct.retain_direct_lookup(store, failure, provider_binding="local/account-1", **options)
        if sys.argv[3:]:
            with InterruptedStore("torn.sqlite") as interrupted:
                direct.retain_direct_lookup(interrupted, failure, provider_binding="local/account-1", **options)
    else:
        raise AssertionError("Expected an unresolved submission")
'''

READER = r'''
path, binding = sys.argv[3:]
with TurnStore(path, read_only=True) as store:
    options = locate(store)
    try:
        lookup = direct.inspect_direct_lookup(store, provider, provider_binding=binding, **options)
    except (ValueError, ResponsesProtocolError) as error:
        print(type(error).__name__, str(error))
    else:
        print(lookup.response_id, "remote=" + lookup.observation["status"], "local=" + lookup.local_status)
'''

FENCE = r'''
with TurnStore(path) as store:
    options = locate(store)
    try:
        TurnRunner(provider, store=store).run(options["session_id"], "Successor", model="example")
    except TurnError as blocked:
        if blocked.code != "needs_reconciliation":
            raise
        print(blocked.code)
    else:
        raise AssertionError("Successor escaped the fence")
'''
READER += FENCE

SUBMISSION = ("/native/submit", {"model": "example", "dialogue": [{"speaker": "user", "parts": "Question"}]})
INSPECTION = ("/native/inspect/native-42", None)

def journal(path, *, torn=False):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
        assert database.execute("SELECT session_id,response_json FROM turns").fetchall() == [("release", None)]
        assert database.execute("SELECT count(*) FROM messages").fetchone() == (0,)
        effects = database.execute("SELECT effect_id,call_id,tool_call_json,result_json FROM effects ORDER BY rowid").fetchall()
        model, diagnostic = effects
        assert json.loads(model[2])["type"] == "model_request" and model[3] is None
        call = json.loads(diagnostic[2])
        assert call["type"] == "direct_lookup" and (diagnostic[3] is None) == torn
        assert call["arguments"] == {
            "schema": "plaino.direct_lookup/1", "model_effect_id": model[0], "model_call_id": model[1],
            "provider_binding": "local/account-1", "response_id": "native-42",
        }
        events = database.execute("SELECT * FROM events ORDER BY rowid").fetchall()
        assert len(events) == (3 if torn else 4)
        assert "never-journal-this" not in repr((events, effects))
        return events, effects

def test_installed_restart_inspects_native_unknown(tmp_path, native):
    run, requests, _ = native
    guide = (Path(__file__).resolve().parents[1] / "docs/direct-readback.md").read_text(encoding="utf-8")
    guide = guide.split("```python\n")[1].split("```")[0]
    run(guide + '''
try:
    submit("native.sqlite", provider)
except TurnError as failure:
    if failure.code != "boundary_error":
        raise
else:
    raise AssertionError("Expected the original unknown failure")
''', optimized=True)
    path = tmp_path / "native.sqlite"
    before = journal(path)
    assert requests == [SUBMISSION]
    output = run(guide + '''
path = Path(sys.argv[3])
lookup = inspect_saved(path, provider)
print(lookup.response_id, "remote=" + lookup.observation["status"], "local=" + lookup.local_status)
''' + FENCE, path, optimized=True)
    assert output.splitlines() == ["native-42 remote=completed local=unknown", "needs_reconciliation"]
    assert requests == [SUBMISSION, INSPECTION]
    assert journal(path) == before
    print(output)

def test_incomplete_or_foreign_lookup_stays_fenced(tmp_path, native):
    run, requests, _ = native
    run(WRITER, "interrupt-copy", expected=73)
    for filename, binding, reason in (("torn.sqlite", "local/account-1", "Incomplete"),
                                      ("native.sqlite", "local/account-2", "binding mismatch")):
        path = tmp_path / filename
        before = journal(path, torn=filename == "torn.sqlite")
        output = run(READER, path, binding)
        assert output.startswith("ValueError ") and reason in output
        assert output.splitlines()[-1] == "needs_reconciliation"
        assert journal(path, torn=filename == "torn.sqlite") == before
        print(output)
    assert requests == [SUBMISSION]

def test_installed_wrong_identity_cannot_release_successor(tmp_path, native):
    run, requests, reply = native
    run(WRITER)
    path = tmp_path / "native.sqlite"
    before = journal(path)
    reply["turn"] = "other-operation"
    output = run(READER, path, "local/account-1")
    assert output.splitlines() == ["ResponsesProtocolError Inspection response identity mismatch", "needs_reconciliation"]
    assert requests == [SUBMISSION, INSPECTION]
    assert journal(path) == before

@pytest.fixture
def unknown(tmp_path, request):
    calls = []
    class Service:
        def submit(self, request):
            calls.append(request)
            return {"turn": "native-42", "state": "unknown", "segments": [], "secret": "private"}
    provider = FixtureProvider(Service(), capabilities=ProviderCapabilities(message_roles={"user"}, instructions=True))
    binding = getattr(request, "param", "direct")
    client = provider if binding == "direct" else make_dataclass("Client", ["create"], slots=True)(
        provider.create if binding == "slots" else partial(provider.create))
    with TurnStore(tmp_path / "direct.sqlite") as store:
        store.create_session("release")
        store.begin_turn("release", "earlier", {"input": "large" * 5000})
        with pytest.raises(TurnError) as caught:
            TurnRunner(client, store=store).run("release", "Question", model="example", instructions="Literal")
        assert len(calls) == 1
        locator, = store.unobserved_page(limit=1, max_metadata_bytes=2048)["rows"]
        assert locator["turn_position"] == 2
        options = dict(session_id="release", effect_id=locator["effect_id"], provider_binding="local/account-1",
                       limit=1, max_effects=3, max_bytes=8192, after_id=1, upper_id=2)
        yield store, caught.value, options

def test_capture_requires_the_actual_unobserved_initial_failure_and_bounded_row(unknown):
    store, failure, options = unknown
    before = store.events("release")
    for changes in ({"session_id": "other"}, {"effect_id": "other"}, {"after_id": 2},
                    {"upper_id": 1}, {"max_effects": 0}, {"max_bytes": 1}, {"provider_binding": " "}):
        with pytest.raises(ValueError):
            retain_direct_lookup(store, failure, **(options | changes))
    result = failure.result
    for invalid in (RuntimeError(), TurnError("missing result"), failure.__cause__):
        with pytest.raises(ValueError):
            retain_direct_lookup(store, invalid, **options)
    for changed in (object(), replace(result, response_ids=("prior",)),
                    replace(result, telemetry=result.telemetry | {"model": "other"}),
                    replace(result, telemetry=result.telemetry | {"status": "cancelled"})):
        failure.result = changed
        with pytest.raises(ValueError):
            retain_direct_lookup(store, failure, **options)
    failure.result = result
    cause = failure.__cause__
    failure.__cause__ = TimeoutError("no native handle")
    with pytest.raises(ValueError):
        retain_direct_lookup(store, failure, **options)
    failure.__cause__ = cause
    for malformed in (None, "", "bad\nline", "\ud800", "\u00e9" * 257):
        cause.response_id = malformed
        with pytest.raises(ValueError):
            retain_direct_lookup(store, failure, **options)
    assert store.events("release") == before
    cause.response_id = "native-42"
    retain_direct_lookup(store, failure, **options)
    captured = store.events("release")
    for identity in ("native-42", "conflicting"):
        cause.response_id = identity
        with pytest.raises(ValueError):
            retain_direct_lookup(store, failure, **options)
    assert store.events("release") == captured

class Inspector:
    capabilities = ProviderCapabilities(outcome_inspection=True)
    def __init__(self):
        self.calls = []
        self.reply = {"id": "native-42", "status": "in_progress", "detail": [1]}
    def inspect_response(self, response_id):
        self.calls.append(response_id)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

def test_each_explicit_inspection_returns_detached_evidence_or_propagates_once(unknown):
    store, failure, options = unknown
    diagnostic = retain_direct_lookup(store, failure, **options)
    options["turn_id"] = failure.result.turn_id
    before = store.events("release")
    provider = Inspector()
    provider.capabilities = ProviderCapabilities()
    with pytest.raises(UnsupportedCapability):
        inspect_direct_lookup(store, provider, **options)
    provider.capabilities = ProviderCapabilities(outcome_inspection=True)
    with pytest.raises(ValueError, match="max_effects"):
        inspect_direct_lookup(store, provider, **(options | {"max_effects": 1}))
    assert provider.calls == []
    readback = inspect_direct_lookup(store, provider, **options)
    assert readback.diagnostic_effect_id == diagnostic and readback.effect_id == options["effect_id"]
    assert readback.local_status == "unknown" and readback.observation["status"] == "in_progress"
    provider.reply["detail"].append(2)
    assert readback.observation["detail"] == [1]
    provider.reply = {"id": "wrong"}
    with pytest.raises(ResponsesProtocolError):
        inspect_direct_lookup(store, provider, **options)
    provider.reply = TimeoutError("inspection interrupted")
    with pytest.raises(TimeoutError):
        inspect_direct_lookup(store, provider, **options)
    assert store.events("release") == before
    store.record_observation(options["turn_id"], options["effect_id"], {"operator_evidence": "resolved"})
    with pytest.raises(ValueError):
        inspect_direct_lookup(store, provider, **options)
    assert provider.calls == ["native-42"] * 3

@pytest.mark.parametrize("change", ["different_request", "tools", "call_id", "foreign_link", "extra_attempt"])
def test_corrupt_or_competing_evidence_prevents_inspection(unknown, change, tmp_path):
    store, failure, options = unknown
    diagnostic = retain_direct_lookup(store, failure, **options)
    turn_id = failure.result.turn_id
    if change == "extra_attempt":
        store.record_attempt(turn_id, "extra", {"type": "direct_lookup", "name": "duplicate",
                                               "call_id": "extra", "arguments": {}})
    else:
        effect_id = options["effect_id"]
        with closing(sqlite3.connect(tmp_path / "direct.sqlite")) as database, database:
            if change == "different_request":
                database.execute("UPDATE effects SET tool_call_json=json_set(tool_call_json,"
                                 "'$.arguments.input[0].content','changed') WHERE effect_id=?", (effect_id,))
            elif change == "tools":
                database.execute("UPDATE turns SET request_json=json_set(request_json,'$.tools',json('[]')) "
                                 "WHERE turn_id=?", (turn_id,))
                database.execute("UPDATE effects SET tool_call_json=json_set(tool_call_json,"
                                 "'$.arguments.tools',json('[]')) WHERE effect_id=?", (effect_id,))
            elif change == "call_id":
                database.execute("UPDATE effects SET call_id='other' WHERE effect_id=?", (effect_id,))
            else:
                database.execute("UPDATE effects SET tool_call_json=json_set(tool_call_json,"
                                 "'$.arguments.model_call_id','foreign') WHERE effect_id=?", (diagnostic,))
    provider = Inspector()
    with pytest.raises(ValueError):
        inspect_direct_lookup(store, provider, turn_id=turn_id, **options)
    assert not provider.calls

@pytest.mark.parametrize("origin", ["fresh", "propagated"])
def test_pre_dispatch_native_unknown_cannot_capture_or_inspect(tmp_path, origin, unknown):
    class Client:
        def submit(self, request):
            calls.append(request)
            raise AssertionError("pre-dispatch checkpoint must prevent submission")
        def inspect(self, identity):
            calls.append(identity)
            raise AssertionError("pre-dispatch checkpoint must prevent lookup")
    calls = []
    provider = FixtureProvider(Client(), capabilities=Inspector.capabilities)
    foreign = Future()
    foreign.set_exception(unknown[1].__cause__)
    path = tmp_path / "pre-dispatch.sqlite"
    with TurnStore(path) as store:
        store.create_session("release")
        class Checkpoint:
            def checkpoint(self):
                if store.unobserved_page(limit=1, max_metadata_bytes=4096)["rows"]:
                    if origin == "propagated":
                        foreign.result()
                    raise ProviderOutcomeUnknown("other-operation", {"turn": "other-operation"})
        with pytest.raises(TurnError) as caught:
            TurnRunner(provider, store=store).run("release", "Question", model="example", cancel=Checkpoint())
        locator, = store.unobserved_page(limit=1, max_metadata_bytes=4096)["rows"]
        options = dict(session_id="release", effect_id=locator["effect_id"], provider_binding="local/account-1",
                       limit=1, max_effects=3, max_bytes=8192, after_id=0, upper_id=1)
        before = store.events("release")
        with pytest.raises(ValueError):
            retain_direct_lookup(store, caught.value, **options)
        assert store.events("release") == before
        assert not calls
    with TurnStore(path, read_only=True) as store:
        with pytest.raises(ValueError):
            inspect_direct_lookup(store, provider, turn_id=locator["turn_id"], **options)
    assert not calls

@pytest.mark.parametrize("unknown", ["slots", "partial"], indirect=True)
def test_wrapped_create_captures_and_reopens(tmp_path, unknown):
    store, failure, options = unknown
    retain_direct_lookup(store, failure, **options)
    before = store.events("release")
    store.close()
    with TurnStore(tmp_path / "direct.sqlite", read_only=True) as store:
        row, = store.unobserved_page(limit=1, max_metadata_bytes=4096)["rows"]
        inspector = Inspector()
        readback = inspect_direct_lookup(store, inspector, turn_id=row["turn_id"], **options)
        assert readback.response_id == "native-42" and readback.local_status == "unknown"
        assert inspector.calls == ["native-42"] and store.events("release") == before

def test_inspection_snapshot_rejects_key_coercion_and_preserves_admitted_depth(unknown):
    store, failure, options = unknown
    retain_direct_lookup(store, failure, **options)
    options["turn_id"] = failure.result.turn_id
    provider = Inspector()
    before = store.events("release")
    cycle = []
    cycle.append(cycle)
    for detail, reason in (({1: "first", "1": "second"}, "non-string key"), (object(), "unsupported value"),
                           (["\ud800"], "Unicode"), ({"\udfff": "x"}, "Unicode"),
                           (cycle, "cycle"), (float("nan"), "unsupported value")):
        provider.reply = {"id": "native-42", "detail": detail}
        count = len(provider.calls)
        with pytest.raises(ResponsesProtocolError, match=reason):
            inspect_direct_lookup(store, provider, **options)
        assert provider.calls[count:] == ["native-42"] and store.events("release") == before
    detail = "leaf\U0001f680"
    for _ in range(5000):
        detail = [detail]
    class Native:
        def submit(self, request):
            raise AssertionError("Inspection must not resubmit")
        def inspect(self, identity):
            calls.append(identity)
            return {"turn": identity, "state": "done", "segments": [], "detail": detail}
    calls = []
    provider = FixtureProvider(Native(), capabilities=provider.capabilities,
                               snapshot_limits=SnapshotLimits(max_depth=5100))
    readback = inspect_direct_lookup(store, provider, **options)
    assert calls == ["native-42"]
    cursor = readback.observation["provider_evidence"]["detail"]
    assert cursor is not detail
    for _ in range(5000):
        assert type(cursor) is list and len(cursor) == 1
        cursor = cursor[0]
    assert cursor == "leaf\U0001f680"
    assert store.events("release") == before
