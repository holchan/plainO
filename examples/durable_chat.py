"""Preview by default; --send deliberately submits one bounded governed turn.

Run with plainO installed. No checkout path injection or implicit provider is
used. Serialize processes sharing a session, including reconciliation commands.
"""

import argparse
import json
import os
from pathlib import Path

from plaino.context import Record, Source, select
from plaino.conversation_context import ConversationBinding, prepare_conversation_context
from plaino.governing_state import GoverningStore
from plaino.responses import ResponsesClient
from plaino.session import prepare_conversation_history
from plaino.store import TurnStore
from plaino.streaming_store import DurableStreamingTurnError, DurableStreamingTurnRunner


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--state", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--governing-state", required=True)
    parser.add_argument("--project-scope", required=True)
    parser.add_argument("--send", action="store_true", help="submit one request; otherwise preview only")
    args = parser.parse_args(argv)
    if not Path(args.governing_state).is_file():
        parser.error("provide an existing governing store")
    if not args.prompt.strip() or len(args.prompt.encode("utf-8")) > 65536:
        parser.error("prompt must be nonblank and at most 65536 UTF-8 bytes")

    # Provider construction is explicit and does not submit. Preview does not
    # resolve a credential, create a turn store or register any tool/grant.
    client = ResponsesClient(args.base_url,
                             api_key=os.environ[args.api_key_env] if args.send else None,
                             timeout=30)
    history = []
    if Path(args.state).exists():
        with TurnStore(args.state, read_only=True) as store:
            runner = DurableStreamingTurnRunner(client, store)
            pending = [t for t in runner.recover(args.session_id)
                       if t["status"] not in ("published", "reconciled")]
            if pending:
                print(json.dumps({"unresolved": [
                    {"turn_id": t["turn_id"], "status": t["status"],
                     "effects": [{"effect_id": e["effect_id"], "status": e["status"]}
                                 for e in t["effects"]]} for t in pending
                ]}))
                return 1
            history = prepare_conversation_history(store.messages(args.session_id))

    def passage(key, role, text):
        record = Record(Source(args.session_id, key, "saved", role), text)
        return select(record, start=0, end=len(text))

    authority = GoverningStore(args.governing_state).load(args.project_scope)
    prepared = prepare_conversation_context(
        ConversationBinding(args.project_scope, args.session_id, authority.revision),
        authority=authority, model=args.model,
        current_input=passage("current-input", "user", args.prompt),
        recent=tuple(passage(f"message-{i}", m["role"], m["content"])
                     for i, m in enumerate(history)),
        max_items=128, max_bytes=262144, max_request_bytes=524288,
    )
    if not args.send:
        print(json.dumps({"project": args.project_scope, "session": args.session_id,
                          "authority_revision": authority.revision,
                          "preview": prepared.request.payload}, ensure_ascii=False))
        return 0
    # The runner validates and retains the complete preparation basis before
    # I/O. It publishes only this turn into the canonical conversation history.
    with TurnStore(args.state) as store:
        import sqlite3
        try:
            store.create_session(args.session_id)
        except sqlite3.IntegrityError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY:
                raise
        runner = DurableStreamingTurnRunner(client, store,
                                            max_request_chars=524288, max_stored_chars=8_000_000)
        try:
            result = runner.run(args.session_id, args.prompt, model=args.model,
                                prepared_context=prepared, authority=authority)
        except DurableStreamingTurnError as error:
            print(json.dumps({"turn_id": error.turn_id, "status": error.code,
                              "next": "Inspect state and reconcile; no automatic replay."}))
            return 1
        for message in result.publication["messages"]:
            if message["role"] == "assistant":
                print(message["content"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
