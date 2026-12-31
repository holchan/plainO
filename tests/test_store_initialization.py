import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from threading import Barrier

import pytest

from plaino.store import TurnStore


def schema(connection):
    return connection.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY type, name"
    ).fetchall()


def seed_incompatible(path):
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        connection.execute("CREATE TABLE effects(sentinel TEXT)")
        connection.execute("INSERT INTO effects VALUES ('untouched')")
        return schema(connection)


def assert_unchanged(path, original):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as reader:
        assert schema(reader) == original
        assert reader.execute("SELECT * FROM effects").fetchall() == [("untouched",)]
        assert reader.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        writer.rollback()


def test_failed_setup_preserves_original_schema_data_and_releases_connection(tmp_path, monkeypatch):
    path = tmp_path / "existing.sqlite"
    original = seed_incompatible(path)
    connect = sqlite3.connect
    acquired = []

    def capture(*args, **kwargs):
        connection = connect(*args, **kwargs)
        acquired.append(connection)
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", capture)
        with pytest.raises(sqlite3.OperationalError, match="no such column: turn_id"):
            TurnStore(path)
    assert_unchanged(path, original)
    assert len(acquired) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        acquired[0].execute("SELECT 1")


def test_failed_fresh_setup_rolls_back_every_schema_object(tmp_path, monkeypatch):
    path = tmp_path / "fresh.sqlite"
    connect = sqlite3.connect

    def deny_index(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_authorizer(
            lambda action, *details: sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_CREATE_INDEX else sqlite3.SQLITE_OK
        )
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", deny_index)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            TurnStore(path)
    with closing(connect(path, timeout=0, isolation_level=None)) as reader:
        assert schema(reader) == []
        reader.execute("BEGIN EXCLUSIVE")
        reader.rollback()


def exception_leaves(error):
    if isinstance(error, BaseExceptionGroup):
        return [leaf for child in error.exceptions for leaf in exception_leaves(child)]
    return [error]


@pytest.mark.parametrize("fail_rollback,fail_close", [(True, False), (False, True), (True, True)])
def test_cleanup_failures_propagate_with_primary_error(tmp_path, monkeypatch, fail_rollback, fail_close):
    path = tmp_path / "existing.sqlite"
    original = seed_incompatible(path)
    rollback_error = sqlite3.OperationalError("injected rollback failure")
    close_error = sqlite3.OperationalError("injected close failure")
    cleanup = []

    class FailingCleanup(sqlite3.Connection):
        def rollback(self):
            cleanup.append("rollback")
            if fail_rollback:
                raise rollback_error
            super().rollback()

        def close(self):
            cleanup.append("close")
            super().close()
            if fail_close:
                raise close_error

    connect = partial(sqlite3.connect, factory=FailingCleanup)
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect)
        with pytest.raises(ExceptionGroup) as caught:
            TurnStore(path)
    failures = exception_leaves(caught.value)
    assert isinstance(failures[0], sqlite3.OperationalError)
    assert str(failures[0]) == "no such column: turn_id"
    assert failures[1:] == ([rollback_error] if fail_rollback else []) + ([close_error] if fail_close else [])
    assert cleanup == ["rollback", "close"]
    assert_unchanged(path, original)


def test_fresh_schema_is_one_deferred_transaction_and_retains_settings(tmp_path, monkeypatch):
    path = tmp_path / "fresh.sqlite"
    connect = sqlite3.connect
    transactions = []
    ddl_transactions = []

    def trace_setup(*args, **kwargs):
        connection = connect(*args, **kwargs)

        def trace(statement):
            operation = statement.strip().split()[0].rstrip(";")
            if operation in {"BEGIN", "COMMIT", "ROLLBACK"}:
                transactions.append(statement.strip().rstrip(";"))
            if operation == "CREATE":
                ddl_transactions.append(connection.in_transaction)

        connection.set_trace_callback(trace)
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", trace_setup)
        with TurnStore(path) as store:
            assert transactions == ["BEGIN DEFERRED", "COMMIT"]
            assert ddl_transactions == [True] * 7
            assert store._connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert store._connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
            assert store._connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
            assert store._connection.execute("PRAGMA synchronous").fetchone()[0] == 2
            store.create_session("chat")
    with closing(connect(path)) as reader:
        assert {row[1] for row in schema(reader) if not row[1].startswith("sqlite_")} == {
            "sessions", "messages", "turns", "effects", "events", "effects_by_turn", "publications_by_turn",
        }


@pytest.mark.parametrize("read_only", [False, True])
def test_healthy_reopen_does_not_reserve_writer_or_mutate_schema(tmp_path, read_only):
    path = tmp_path / "chat.sqlite"
    with TurnStore(path) as store:
        store.create_session("saved")
    with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as writer:
        original = schema(writer)
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO sessions VALUES ('pending')")
        with TurnStore(path, read_only=read_only) as reader:
            assert reader.sessions(max_sessions=2, max_metadata_bytes=12) == ("saved",)
            writer.commit()
            assert reader.sessions(max_sessions=2, max_metadata_bytes=12) == ("saved", "pending")
        assert schema(writer) == original
    before = path.read_bytes()
    with TurnStore(path, read_only=read_only):
        pass
    assert path.read_bytes() == before


@pytest.mark.parametrize("missing_indexes", [False, True])
def test_concurrent_initialization_preserves_sessions_and_existing_evidence(tmp_path, missing_indexes):
    path = tmp_path / "shared.sqlite"
    if missing_indexes:
        with TurnStore(path) as store:
            store.create_session("saved")
            store.append_user_message("saved", "original evidence")
            store.begin_turn("saved", "turn", {"input": "save"})
            store.record_attempt("turn", "effect", {"call_id": "call", "name": "save", "arguments": {}})
        with closing(sqlite3.connect(path, isolation_level=None)) as connection:
            original = schema(connection)
            connection.execute("DROP INDEX effects_by_turn")
            connection.execute("DROP INDEX publications_by_turn")
    start = Barrier(2)

    def create(session):
        start.wait(timeout=10)
        with TurnStore(path) as store:
            store.create_session(session)

    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(create, ("one", "two")))
    with TurnStore(path, read_only=True) as reader:
        assert set(reader.sessions(max_sessions=3, max_metadata_bytes=11)) == (
            {"saved", "one", "two"} if missing_indexes else {"one", "two"}
        )
        if missing_indexes:
            assert reader.messages("saved") == [{"id": 1, "role": "user", "content": "original evidence"}]
            pending, = reader.recover("saved")
            assert pending["status"] == "needs_reconciliation"
            assert pending["effects"][0]["effect_id"] == "effect"
    if missing_indexes:
        with closing(sqlite3.connect(path)) as connection:
            assert schema(connection) == original
        with TurnStore(path) as store:
            with pytest.raises(ValueError):
                store.publish_turn("turn", {"output": "not settled"})
            assert store.recover("saved")[0]["status"] == "needs_reconciliation"
