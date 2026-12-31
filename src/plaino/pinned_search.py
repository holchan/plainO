"""Literal search over an explicit, all-or-none set of file revisions."""

from collections.abc import Iterator
from contextlib import contextmanager

from plaino.search_tools import SearchRequest, SearchSources, StandardSearchProvider


class _PinnedSources:
    """Narrow the standard matcher's candidates without changing scan accounting."""

    def __init__(self, sources: SearchSources, request: SearchRequest):
        self._sources = sources
        self.pending = {path for path, revision in request.expected_revisions}
        self._listed_links: set[str] = set()
        self.checkpoint = sources.checkpoint
        self.reasons = sources.reasons
        self.issues = sources.issues
        self.issue = sources.issue
        self.outcome = sources.outcome

    def match(self, request: SearchRequest) -> dict:
        """Only a successful listing distinguishes an unsafe child from a failed ancestor reopen."""
        sources = self._sources
        open_source = sources._open
        instance_override = "_open" in vars(sources)

        @contextmanager
        def observe_open(parts, *, directory):
            with open_source(parts, directory=directory) as handles:
                before = len(self.issues)
                yield handles
                if not directory or len(self.issues) == before:
                    return
                parent = "/".join(parts)
                for issue in self.issues[before:]:
                    path = issue["path"]
                    if issue["code"] == "unsafe_path" and path and path.rpartition("/")[0] == parent:
                        self._listed_links.add(path)

        sources._open = observe_open
        try:
            return StandardSearchProvider().execute(self, request)
        finally:
            if instance_override:
                sources._open = open_source
            else:
                del sources._open

    def paths(self) -> Iterator[dict]:
        for candidate in self._sources.paths():
            if candidate["path"] in self.pending:
                yield candidate

    def read(self, path: str) -> dict | None:
        if path not in self.pending:
            raise ValueError("Select a pinned source.")
        snapshot = self._sources.read(path)
        if snapshot is not None:
            self.pending.remove(path)
        return snapshot

    def only_unrelated_links(self, request: SearchRequest) -> bool:
        if not self.issues or len(self._listed_links) != len(self.issues):
            return False
        for path, _ in request.expected_revisions:
            while path:
                if path in self._listed_links:
                    return False
                path = path.rpartition("/")[0]
        return True


class PinnedSearchProvider:
    """Search only selected paths and release matches only for a complete check."""

    def execute(self, sources: SearchSources, request: SearchRequest) -> dict:
        if request.operation != "text_search" or not request.expected_revisions:
            return {"error": {"code": "pinned_text_required",
                              "message": "Use text search with nonempty expected_revisions."}}

        selected = _PinnedSources(sources, request)
        outcome = selected.match(request)
        if outcome["status"] == "complete" and selected.pending:
            outcome["status"] = "unavailable"
        elif (outcome["status"] == "unavailable" and not selected.pending
              and not outcome["limits_reached"]
              and selected.only_unrelated_links(request)):
            outcome["status"] = "complete"
        if outcome["status"] != "complete":
            outcome["results"] = []
        return outcome
