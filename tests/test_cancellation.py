import gc
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from queue import Queue
import subprocess
import sys
import threading
import weakref

import pytest

from plaino.cancellation import CancellationRequested, CancellationToken
from plaino.streaming import iter_sse


def test_checkpoint_preserves_reason_without_claiming_stop_or_remote_outcome():
    token = CancellationToken(turn_id="turn-7")
    token.checkpoint()
    before = token.snapshot()
    assert before.to_mapping() == {
        "turn_id": "turn-7", "requested": False, "reason": None,
        "stopped": False, "external_outcome_unknown": False, "closed": False,
    }
    assert token.request("user left the stream") is True
    with pytest.raises(CancellationRequested) as error:
        token.checkpoint()
    assert error.value.reason == "user left the stream"
    assert error.value.turn_id == "turn-7"
    assert token.turn_id == "turn-7"
    assert token.requested is True
    assert token.reason == "user left the stream"
    assert token.snapshot().stopped is False
    assert token.snapshot().external_outcome_unknown is False
    assert before.requested is False
    with pytest.raises(FrozenInstanceError):
        before.requested = True
    view = token.snapshot().to_mapping()
    view["reason"] = "edited view"
    assert json.loads(json.dumps(token.snapshot().to_mapping()))["reason"] == "user left the stream"


def test_request_is_idempotent_and_first_reason_wins():
    seen = []
    token = CancellationToken()
    token.subscribe(seen.append)
    assert token.request("first") is True
    assert token.request("second") is False
    assert seen == ["first"]
    assert token.reason == "first"


@pytest.mark.parametrize("late", [False, True])
def test_callbacks_run_outside_lock_and_can_reenter_from_another_thread(late):
    token = CancellationToken()
    seen = []
    if late:
        token.request("stop")
    with ThreadPoolExecutor(max_workers=1) as pool:
        def reenter(reason):
            seen.append((reason, token.requested, token.reason))
            assert token.request("reentrant request") is False
            nested = []
            token.subscribe(nested.append)()
            assert nested == ["stop"]
            return token.snapshot()

        def callback(reason):
            # A different thread must acquire the lock while this callback runs.
            assert pool.submit(reenter, reason).result(timeout=5).requested is True

        unsubscribe = token.subscribe(callback)
        if not late:
            token.request("stop")
        unsubscribe()
    assert seen == [("stop", True, "stop")]


@pytest.mark.parametrize("late", [False, True])
def test_callback_failures_remain_visible_and_other_callbacks_still_run(late):
    token = CancellationToken()
    seen = []
    error = OSError("callback unavailable")

    def broken(reason):
        seen.append(("broken", reason))
        raise error

    if late:
        token.request("stop")
        with pytest.raises(ExceptionGroup) as failure:
            token.subscribe(broken)
        token.subscribe(lambda reason: seen.append(("healthy", reason)))
    else:
        token.subscribe(broken)
        token.subscribe(lambda reason: seen.append(("healthy", reason)))
        with pytest.raises(ExceptionGroup) as failure:
            token.request("stop")
    assert failure.value.exceptions == (error,)
    assert seen == [("broken", "stop"), ("healthy", "stop")]
    assert token.request("retry") is False
    assert token.reason == "stop"


def test_process_control_failures_are_not_converted_to_ordinary_exceptions():
    token = CancellationToken()
    seen = []

    def interrupt(reason):
        raise KeyboardInterrupt()

    token.subscribe(interrupt)
    token.subscribe(seen.append)
    with pytest.raises(BaseExceptionGroup) as failure:
        token.request()
    assert not isinstance(failure.value, Exception)
    assert isinstance(failure.value.exceptions[0], KeyboardInterrupt)
    assert seen == ["cancelled"]


def test_concurrent_subscribe_and_request_deliver_once_with_one_winning_reason():
    token = CancellationToken()
    barrier = threading.Barrier(25, timeout=5)
    calls = []
    call_lock = threading.Lock()

    def subscribe(index):
        barrier.wait()

        def callback(reason):
            with call_lock:
                calls.append((index, reason))

        token.subscribe(callback)

    def request(index):
        barrier.wait()
        reason = f"request-{index}"
        return reason, token.request(reason)

    with ThreadPoolExecutor(max_workers=24) as pool:
        subscribers = [pool.submit(subscribe, index) for index in range(16)]
        requesters = [pool.submit(request, index) for index in range(8)]
        barrier.wait()
        for future in subscribers:
            future.result(timeout=5)
        results = [future.result(timeout=5) for future in requesters]
    winners = [reason for reason, accepted in results if accepted]
    assert len(winners) == 1
    assert sorted(index for index, _reason in calls) == list(range(16))
    assert {reason for _index, reason in calls} == {winners[0]}
    assert token.reason == winners[0]


@pytest.mark.parametrize("teardown", ["unsubscribe", "close"])
def test_teardown_discards_pending_callback_while_claimed_callback_finishes(teardown):
    token = CancellationToken()
    entered, release = threading.Event(), threading.Event()
    seen = []

    def blocking(reason):
        entered.set()
        assert release.wait(5), "test did not release callback"
        seen.append(("claimed", reason))

    token.subscribe(blocking)
    unsubscribe = token.subscribe(lambda reason: seen.append(("pending", reason)))
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(token.request, "stop")
        try:
            assert entered.wait(5), "callback did not start"
            if teardown == "close":
                token.close()
                token.close()
            else:
                unsubscribe()
                unsubscribe()
            assert not request.done()
        finally:
            release.set()
        assert request.result(timeout=5) is True
    assert seen == [("claimed", "stop")]


@pytest.mark.parametrize("teardown", ["unsubscribe", "close", "request"])
def test_teardown_releases_callback_resources_even_if_unsubscribe_handle_is_kept(teardown):
    token = CancellationToken()

    class Callback:
        def __call__(self, reason):
            pass

    callback = Callback()
    reference = weakref.ref(callback)
    unsubscribe = token.subscribe(callback)
    del callback
    assert reference() is not None
    {"unsubscribe": unsubscribe, "close": token.close, "request": token.request}[teardown]()
    gc.collect()
    assert reference() is None
    unsubscribe()


def test_close_does_not_request_stop_and_late_request_still_has_a_checkpoint():
    token = CancellationToken()
    seen = []
    token.subscribe(seen.append)
    token.close()
    token.close()
    assert token.snapshot().closed is True
    assert token.requested is False
    assert token.wait(0) is False
    token.checkpoint()
    with pytest.raises(RuntimeError, match="closed"):
        token.subscribe(seen.append)
    assert token.request("late request") is True
    assert token.wait(0) is True
    with pytest.raises(CancellationRequested):
        token.checkpoint()
    assert token.snapshot().stopped is False
    assert seen == []


@pytest.mark.parametrize("teardown", ["unsubscribe", "close", "request"])
def test_callback_resource_finalizers_can_acquire_token_lock(teardown):
    token = CancellationToken()
    released = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        class Callback:
            def __call__(self, reason):
                pass

            def __del__(self):
                probe = pool.submit(token.snapshot)
                try:
                    probe.result(timeout=5)
                except TimeoutError:
                    released.append(False)
                else:
                    released.append(True)

        first = token.subscribe(Callback())
        second = token.subscribe(Callback())
        if teardown == "unsubscribe":
            first()
            second()
        else:
            getattr(token, teardown)()
    assert released == [True, True]


@pytest.mark.parametrize("method", ["mark_stopped", "mark_unknown"])
def test_observations_require_request_and_are_independently_idempotent(method):
    token = CancellationToken()
    with pytest.raises(RuntimeError, match="after requesting"):
        getattr(token, method)()
    token.request("stop")
    assert getattr(token, method)() is True
    assert getattr(token, method)() is False
    other = "mark_unknown" if method == "mark_stopped" else "mark_stopped"
    assert getattr(token, other)() is True
    token.close()
    assert getattr(token, method)() is False
    assert token.snapshot().stopped is True
    assert token.snapshot().external_outcome_unknown is True


def test_stream_adapter_wakes_and_stops_at_checkpoint_preserving_partial_output():
    token = CancellationToken(turn_id="stream")
    incoming = Queue()
    partial = threading.Event()
    output = []

    def adapter():
        unsubscribe = token.subscribe(lambda _reason: incoming.put(None))
        try:
            while True:
                token.checkpoint()
                event = incoming.get(timeout=5)
                token.checkpoint()
                output.append(event)
                partial.set()
        except CancellationRequested:
            token.mark_stopped()
        finally:
            unsubscribe()

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(adapter)
        try:
            incoming.put("partial response")
            assert partial.wait(5), "stream did not produce partial output"
            token.request("user stopped")
            worker.result(timeout=5)
        finally:
            incoming.put(None)
    assert output == ["partial response"]
    assert token.snapshot().stopped is True
    assert token.snapshot().external_outcome_unknown is False


def test_cancel_before_tool_checkpoint_prevents_attempt(tmp_path):
    token = CancellationToken()
    effect = tmp_path / "effect.txt"
    token.request("do not submit")
    with pytest.raises(CancellationRequested):
        token.checkpoint()
        effect.write_text("submitted", encoding="utf-8")
    token.mark_stopped()
    assert not effect.exists()
    assert token.snapshot().external_outcome_unknown is False


def test_request_after_checkpoint_cannot_undo_started_effect_or_publish_success(tmp_path):
    token = CancellationToken(turn_id="tool")
    effect = tmp_path / "effect.txt"
    crossed_checkpoint, release = threading.Event(), threading.Event()
    published = []

    def tool_adapter():
        token.checkpoint()
        crossed_checkpoint.set()
        assert release.wait(5), "test did not release effect"
        with effect.open("a", encoding="utf-8") as stream:
            stream.write("submitted\n")
        # Inject a lost acknowledgement AFTER the real filesystem effect.
        raise ConnectionError("acknowledgement lost")

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(tool_adapter)
        try:
            assert crossed_checkpoint.wait(5), "tool did not reach boundary"
            token.request("caller stopped waiting")
            assert token.snapshot().stopped is False
        finally:
            release.set()
        with pytest.raises(ConnectionError):
            published.append(worker.result(timeout=5))
    token.mark_unknown()
    token.mark_stopped()
    assert effect.read_text(encoding="utf-8").splitlines() == ["submitted"]
    assert published == []
    assert token.snapshot().to_mapping() == {
        "turn_id": "tool", "requested": True, "reason": "caller stopped waiting",
        "stopped": True, "external_outcome_unknown": True, "closed": False,
    }
    # Further local work observes the request; it cannot silently retry the tool.
    with pytest.raises(CancellationRequested):
        token.checkpoint()
    assert effect.read_text(encoding="utf-8") == "submitted\n"


@pytest.mark.parametrize("action,expected", [("request", True), ("close", False)])
def test_waiter_wakes_on_request_or_teardown(action, expected):
    token = CancellationToken()
    ready = threading.Event()

    def waiter():
        ready.set()
        return token.wait(30)

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(waiter)
        try:
            assert ready.wait(5)
            getattr(token, action)()
            assert waiting.result(timeout=5) is expected
        finally:
            token.close()
            if not waiting.done():
                token.request("test cleanup")
    assert token.wait(0) is expected


def test_wait_does_not_depend_on_callback_completion():
    token = CancellationToken()
    entered, release = threading.Event(), threading.Event()

    def callback(reason):
        entered.set()
        assert release.wait(5)

    token.subscribe(callback)
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(token.request)
        try:
            assert entered.wait(5)
            assert token.wait(0) is True
            assert not request.done()
        finally:
            release.set()
        request.result(timeout=5)


def test_wait_timeout_and_turn_scopes_are_independent_even_with_same_label():
    first = CancellationToken(turn_id="same-label")
    second = CancellationToken(turn_id="same-label")
    assert second.wait(0.001) is False
    first.request("only first")
    assert first.wait(0) is True
    assert second.wait(0) is False
    assert second.requested is False
    second.checkpoint()
    first.close()
    second.subscribe(lambda reason: None)()


@pytest.mark.parametrize("reason", [
    None, "", "  ", 1,
    pytest.param("private-reason\ud800", id="high-surrogate"),
    pytest.param("private-reason\udfff", id="low-surrogate"),
    pytest.param("private-reason\ud83d\ude00", id="adjacent-surrogate-pair"),
])
@pytest.mark.parametrize("closed", [False, True])
def test_invalid_reason_does_not_change_state(reason, closed):
    token = CancellationToken(turn_id="turn-7")
    seen = []
    token.subscribe(seen.append)
    if closed:
        token.close()
    before = token.snapshot()
    with pytest.raises(ValueError) as error:
        token.request(reason)
    expected_error = (
        "cancellation reason must contain only Unicode scalar values"
        if isinstance(reason, str) and reason.startswith("private-reason")
        else "cancellation reason must be a nonempty string"
    )
    assert str(error.value) == expected_error
    assert error.value.__cause__ is None
    assert error.value.__context__ is None
    assert token.snapshot() == before
    assert seen == []
    assert token.wait(timeout=0) is False
    token.checkpoint()

    assert token.request("first valid reason") is True
    assert seen == ([] if closed else ["first valid reason"])
    assert token.reason == "first valid reason"
    assert token.wait(timeout=0) is True
    with pytest.raises(CancellationRequested) as checkpoint:
        token.checkpoint()
    assert checkpoint.value.reason == "first valid reason"
    assert checkpoint.value.turn_id == "turn-7"
    requested = token.snapshot()
    # Invalid input is still rejected before the already-requested shortcut.
    with pytest.raises(ValueError) as later_error:
        token.request(reason)
    assert str(later_error.value) == expected_error
    assert token.snapshot() == requested
    assert token.request("second valid reason") is False
    assert token.snapshot() == requested
    assert seen == ([] if closed else ["first valid reason"])
    token.close()


@pytest.mark.parametrize("turn_id", [
    "", "  ", 1, False,
    pytest.param("private-turn\ud800", id="high-surrogate"),
    pytest.param("private-turn\udfff", id="low-surrogate"),
    pytest.param("private-turn\ud83d\ude00", id="adjacent-surrogate-pair"),
])
def test_invalid_turn_identity_is_rejected(turn_id):
    with pytest.raises(ValueError) as error:
        CancellationToken(turn_id=turn_id)
    expected_error = (
        "turn_id must contain only Unicode scalar values"
        if isinstance(turn_id, str) and turn_id.startswith("private-turn")
        else "turn_id must be a nonempty string or None"
    )
    assert str(error.value) == expected_error
    assert error.value.__cause__ is None
    assert error.value.__context__ is None


@pytest.mark.parametrize("turn_id,reason", [
    ("  turn-\U0001f600  ", "  stop-\U0001f30d  "),
    ("turn-e\u0301", "stop-a\u0308"),
    (r"turn-\ud83d\ude00", r"stop-\ud800\udfff"),
    (None, "cancelled"),
])
@pytest.mark.parametrize("first_observation", ["mark_stopped", "mark_unknown"])
def test_scalar_labels_remain_exact_through_notifications_and_lifecycle(
    turn_id, reason, first_observation,
):
    token = CancellationToken(turn_id=turn_id)
    expected = {
        "turn_id": turn_id, "requested": False, "reason": None,
        "stopped": False, "external_outcome_unknown": False, "closed": False,
    }

    def assert_mapping():
        mapping = token.snapshot().to_mapping()
        assert mapping == expected
        encoded = json.dumps(mapping, ensure_ascii=False, allow_nan=False).encode(
            "utf-8", errors="strict",
        )
        assert json.loads(encoded.decode("utf-8", errors="strict")) == expected

    assert_mapping()
    seen, late = [], []
    token.subscribe(seen.append)
    assert token.request(reason) is True
    assert token.request("ignored reason") is False
    token.subscribe(late.append)
    assert seen == [reason]
    assert late == [reason]
    assert token.turn_id == turn_id
    assert token.reason == reason
    with pytest.raises(CancellationRequested) as checkpoint:
        token.checkpoint()
    assert checkpoint.value.reason == reason
    assert checkpoint.value.turn_id == turn_id
    expected.update(requested=True, reason=reason)
    assert_mapping()

    assert getattr(token, first_observation)() is True
    assert getattr(token, first_observation)() is False
    expected["stopped" if first_observation == "mark_stopped"
             else "external_outcome_unknown"] = True
    assert_mapping()
    token.close()
    token.close()
    expected["closed"] = True
    assert_mapping()
    assert token.mark_stopped() is (first_observation != "mark_stopped")
    assert token.mark_unknown() is (first_observation != "mark_unknown")
    expected.update(stopped=True, external_outcome_unknown=True)
    assert_mapping()
    assert token.mark_stopped() is False
    assert token.mark_unknown() is False
    assert seen == [reason]
    assert late == [reason]


@pytest.mark.parametrize("timeout", [-1, True, "1", float("nan"), float("inf"),
                                     threading.TIMEOUT_MAX * 2, 10 ** 1000])
def test_invalid_wait_timeout_is_rejected(timeout):
    with pytest.raises(ValueError, match="timeout"):
        CancellationToken().wait(timeout)


def test_callbacks_require_callable_synchronous_work():
    token = CancellationToken()
    with pytest.raises(TypeError, match="callable"):
        token.subscribe(None)

    async def asynchronous(reason):
        pass

    class AsyncCallback:
        async def __call__(self, reason):
            pass

    for callback in (asynchronous, AsyncCallback()):
        with pytest.raises(TypeError, match="synchronous"):
            token.subscribe(callback)
    token.subscribe(lambda reason: asynchronous(reason))
    with pytest.raises(ExceptionGroup) as failure:
        token.request()
    assert isinstance(failure.value.exceptions[0], TypeError)


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("callable_object", [False, True])
def test_async_generator_callbacks_are_rejected_at_subscription(late, callable_object):
    token = CancellationToken()
    entered = []

    async def asynchronous(reason):
        entered.append(reason)
        yield reason

    class AsyncGeneratorCallback:
        async def __call__(self, reason):
            entered.append(reason)
            yield reason

    if late:
        token.request("stop")
    callback = AsyncGeneratorCallback() if callable_object else asynchronous
    with pytest.raises(TypeError, match="synchronous"):
        token.subscribe(callback)
    token.subscribe(entered.append)
    if not late:
        assert token.request("stop") is True
    assert entered == ["stop"]
    assert token.request("retry") is False
    token.close()


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("callable_object", [False, True])
def test_generator_callbacks_are_rejected_at_subscription(late, callable_object):
    token = CancellationToken()
    entered = []

    def generator(reason):
        entered.append(reason)
        yield reason

    class GeneratorCallback:
        def __call__(self, reason):
            entered.append(reason)
            yield reason

    if late:
        token.request("stop")
    callback = GeneratorCallback() if callable_object else generator
    with pytest.raises(TypeError, match="synchronous"):
        token.subscribe(callback)
    token.subscribe(entered.append)
    if not late:
        assert token.request("stop") is True
    assert entered == ["stop"]
    assert token.request("retry") is False
    token.close()


@pytest.mark.parametrize("late", [False, True])
def test_wrapped_async_generator_results_raise_without_suppressing_notifications(late):
    token = CancellationToken()
    entered, calls, seen = [], [], []

    async def asynchronous(reason):
        entered.append(reason)
        yield reason

    def callback(reason):
        calls.append(reason)
        return asynchronous(reason)

    if late:
        token.request("stop")
        with pytest.raises(ExceptionGroup) as failure:
            token.subscribe(callback)
        token.subscribe(seen.append)
    else:
        token.subscribe(callback)
        token.subscribe(seen.append)
        with pytest.raises(ExceptionGroup) as failure:
            token.request("stop")
    assert len(failure.value.exceptions) == 1
    error, = failure.value.exceptions
    assert isinstance(error, TypeError)
    assert "synchronous" in str(error)
    assert entered == []
    assert calls == ["stop"]
    assert seen == ["stop"]
    assert token.request("retry") is False
    assert calls == ["stop"]
    assert token.reason == "stop"
    assert token.snapshot().stopped is False
    token.close()


@pytest.mark.parametrize("late", [False, True])
def test_wrapped_generator_results_raise_without_suppressing_notifications(late):
    token = CancellationToken()
    entered, calls, seen = [], [], []

    def generator(reason):
        entered.append(reason)
        yield reason

    def callback(reason):
        calls.append(reason)
        return generator(reason)

    if late:
        token.request("stop")
        with pytest.raises(ExceptionGroup) as failure:
            token.subscribe(callback)
        token.subscribe(seen.append)
    else:
        token.subscribe(callback)
        token.subscribe(seen.append)
        with pytest.raises(ExceptionGroup) as failure:
            token.request("stop")
    assert len(failure.value.exceptions) == 1
    error, = failure.value.exceptions
    assert isinstance(error, TypeError)
    assert "synchronous" in str(error)
    assert entered == []
    assert calls == ["stop"]
    assert seen == ["stop"]
    assert token.request("retry") is False
    assert calls == ["stop"]
    assert token.reason == "stop"
    assert token.snapshot().stopped is False
    token.close()


def test_blocked_stream_wakeup_remains_visible_when_generator_callback_fails():
    token = CancellationToken(turn_id="stream-generator")
    incoming = Queue()
    ready = threading.Event()
    output, notifications, reads = [], [], []

    def generator_callback(reason):
        notifications.append(reason)
        yield None

    def wrapped_generator_callback(reason):
        return generator_callback(reason)

    def wake(_reason):
        incoming.put(None)

    def chunks():
        yield b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n'
        # Commit to the blocking read: no checkpoint can bypass it after ready.
        ready.set()
        item = incoming.get(timeout=5)
        reads.append(item)
        token.checkpoint()
        raise AssertionError("cancelled read passed its checkpoint")

    def adapter():
        unsubscribe_broken = token.subscribe(wrapped_generator_callback)
        unsubscribe_wake = token.subscribe(wake)
        events = iter_sse(chunks())
        try:
            token.checkpoint()
            for event in events:
                token.checkpoint()
                output.append(event["delta"])
        except CancellationRequested:
            events.close()
            token.mark_stopped()
        finally:
            events.close()
            unsubscribe_broken()
            unsubscribe_wake()

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(adapter)
        try:
            assert ready.wait(5), "parser did not reach the blocking read"
            assert not worker.done()
            with pytest.raises(ExceptionGroup) as failure:
                token.request("user stopped")
            assert len(failure.value.exceptions) == 1
            assert isinstance(failure.value.exceptions[0], TypeError)
            worker.result(timeout=5)
        finally:
            incoming.put(None)
            token.close()
    assert reads == [None]
    assert notifications == []
    assert output == ["partial"]
    assert token.reason == "user stopped"
    assert token.request("retry") is False
    assert token.snapshot().stopped is True
    assert token.snapshot().external_outcome_unknown is False


def test_documented_examples_run():
    guide = Path(__file__).resolve().parents[1] / "docs" / "cancellation.md"
    examples = guide.read_text(encoding="utf-8").split("```python\n")[1:]
    assert len(examples) == 2
    for example in examples:
        exec(compile(example.split("```", 1)[0], str(guide), "exec"), {})


def test_cancellation_api_installed_outside_checkout_without_runtime_dependencies(tmp_path):
    root = Path(__file__).resolve().parents[1]
    destination = tmp_path / "wheels"
    installed = tmp_path / "installed"

    def run(*arguments, cwd=tmp_path):
        result = subprocess.run(
            [sys.executable, *map(str, arguments)], cwd=cwd, capture_output=True,
            text=True, encoding="utf-8", timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run("-m", "pip", "wheel", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", destination, root)
    wheel, = destination.glob("*.whl")
    run("-m", "pip", "install", "--no-index", "--no-deps", "--target", installed, wheel)
    probe = '''
import json, sys
from importlib.metadata import metadata
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import plaino.cancellation as cancellation
cancel = cancellation.CancellationToken(turn_id="installed")
seen = []
cancel.subscribe(seen.append)
cancel.request("stop")
try:
    cancel.checkpoint()
except cancellation.CancellationRequested:
    cancel.mark_stopped()
cancel.mark_unknown()
cancel.close()
print(json.dumps({"state": cancel.snapshot().to_mapping(), "seen": seen,
    "file": str(Path(cancellation.__file__).resolve()),
    "runtime_dependencies": [item for item in metadata("plaino").get_all("Requires-Dist", [])
                             if "extra ==" not in item]}))
'''
    result = json.loads(run("-I", "-S", "-c", probe, installed))
    assert Path(result["file"]).is_relative_to(installed)
    assert result["runtime_dependencies"] == []
    assert result["seen"] == ["stop"]
    assert result["state"] == {
        "turn_id": "installed", "requested": True, "reason": "stop",
        "stopped": True, "external_outcome_unknown": True, "closed": True,
    }
