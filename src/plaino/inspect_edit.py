"""Read-only terminal inspection of a retained direct preview/apply pair."""

import argparse
from dataclasses import asdict
import json
import sqlite3
import sys

from .edit_readback import compare_pending_edit
from .patch_tools import LocalPatchProvider
from .store import TurnStore


class _Refusal(ValueError):
    pass


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(
        "Inspect one pending direct file edit with a retained successful preview. "
        "Never execute, reconcile, or contact a model. Keep exclusive session use."))
    parser.add_argument("--state", required=True, help="existing TurnStore journal")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--turn-id", required=True, help="exact turn; never defaults to latest")
    parser.add_argument("--root", required=True, help="trusted existing project directory")
    parser.add_argument("--turn-position", type=_positive,
                        help="exact journal position; bypass bounded pending-ID discovery")
    parser.add_argument("--effect-id", help="require this exact pending apply effect")
    parser.add_argument("--preview-effect-id", help="select one retained successful preview effect")
    parser.add_argument("--max-effects", type=_positive, default=64,
                        help="selected turn effect limit (default: 64)")
    parser.add_argument("--max-bytes", type=_positive, default=1048576,
                        help="selected recovery row byte limit (default: 1048576)")
    parser.add_argument("--max-file-bytes", type=_positive, default=1048576,
                        help="source and proposed file byte limit (default: 1048576)")
    parser.add_argument("--json", action="store_true", help="print comparison metadata without file bodies")
    return parser


def _position(store: TurnStore, args: argparse.Namespace) -> int:
    if args.turn_position is not None:
        return args.turn_position
    page = store.unobserved_page(limit=100, max_metadata_bytes=65536)
    positions = {row["turn_position"] for row in page["rows"]
                 if row["session_id"] == args.session_id and row["turn_id"] == args.turn_id}
    if len(positions) == 1:
        return positions.pop()
    if not page["exhausted"]:
        raise _Refusal("Pending-ID discovery reached its bound (100 entries / 65536 identity bytes). "
                       "Supply --turn-position from the journal's public recovery metadata.")
    raise _Refusal("No pending attempt for that exact session and turn. Check the references; "
                   "no other turn was selected.")


def _inspect(store: TurnStore, args: argparse.Namespace) -> dict:
    position = _position(store, args)
    page = store.recovery_page(args.session_id, limit=1, after_id=position - 1, upper_id=position,
                               max_effects=args.max_effects, max_bytes=args.max_bytes)
    if len(page["rows"]) != 1 or page["rows"][0]["turn_id"] != args.turn_id:
        raise _Refusal("The position does not identify that exact session and turn.")
    row = page["rows"][0]
    if not row["effects"]:
        raise _Refusal("The selected turn has no retained edit attempt.")
    pending = row["effects"][-1]
    if (pending["status"] != "unknown" or pending["tool_call"].get("name") != "apply_edit"
            or args.effect_id is not None and args.effect_id != pending["effect_id"]):
        raise _Refusal("The selected turn does not end in that pending direct apply.")
    previews = []
    for effect in row["effects"]:
        if effect["status"] == "observed" and effect["tool_call"].get("name") == "preview_edit":
            output = json.loads(effect["result"]["output"])
            if type(output) is dict and output.get("status") == "preview":
                previews.append((effect["effect_id"], output))
    if args.preview_effect_id is not None:
        previews = [entry for entry in previews if entry[0] == args.preview_effect_id]
    if not previews:
        raise _Refusal("No selected retained successful preview. Inspection requires the exact preview/apply pair.")
    if len(previews) != 1:
        choices = ", ".join(json.dumps(entry[0], ensure_ascii=True) for entry in previews)
        raise _Refusal("Several retained previews; select --preview-effect-id from: " + choices)
    preview_id, preview = previews[0]
    provider = LocalPatchProvider(args.root, max_source_bytes=args.max_file_bytes,
                                  max_result_bytes=args.max_file_bytes)
    report = compare_pending_edit(store, provider, session_id=args.session_id, turn_id=args.turn_id,
        turn_position=position, preview_effect_id=preview_id, effect_id=pending["effect_id"],
        max_effects=args.max_effects, max_bytes=args.max_bytes)
    return {"target": preview["path"], **asdict(report)}


def _display(report: dict) -> None:
    state = report["comparison"].get("observed_state", "unknown")
    observations = {
        "original": "The file has the original identity and revision retained in the preview.",
        "expected": "The file bytes match the retained proposal.",
        "other": "The file's identity or revision changed, and its bytes do not match the proposal.",
        "unknown": "The current file could not be verified within the trusted root and read limits.",
    }
    print("Target: " + json.dumps(report["target"], ensure_ascii=True))
    print(f"Observation ({state}): {observations[state]}")
    print("Still unknown: whether the pending apply executed or caused this state. "
          "Matching bytes do not prove causation.")
    print("The apply remains unresolved; reconcile separately with independent evidence. "
          "Nothing was executed or settled.")
    print("Identities: " + json.dumps({key: report[key] for key in (
        "session_id", "turn_id", "turn_position", "preview_effect_id", "effect_id", "operation_id")},
        ensure_ascii=True, sort_keys=True))
    print("Use --json for comparison identities and revisions without file bodies.")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        with TurnStore(args.state, read_only=True) as store:
            report = _inspect(store, args)
    except _Refusal as error:
        print("Inspection refused: " + str(error), file=sys.stderr)
        return 2
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, IndexError, RecursionError):
        print("Inspection refused: evidence, root, or read bounds could not establish a matching direct "
              "preview/apply pair. Check exact references and limits; do not retry the apply.", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=True, sort_keys=True, allow_nan=False))
    else:
        _display(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
