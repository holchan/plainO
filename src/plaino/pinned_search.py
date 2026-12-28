"""Literal search over an explicit, all-or-none set of file revisions."""

from collections.abc import Iterator

from plaino.search_tools import SearchRequest, SearchSources, StandardSearchProvider


class _PinnedSources:
    """Narrow the standard matcher's candidates without changing scan accounting."""

    def __init__(self, sources: SearchSources, request: SearchRequest):
        self._sources = sources
        self.pending = {path for path, revision in request.expected_revisions}
        self.checkpoint = sources.checkpoint
        self.reasons = sources.reasons
        self.issues = sources.issues
        self.issue = sources.issue
        self.outcome = sources.outcome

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


class PinnedSearchProvider:
    """Search only selected paths and release matches only for a complete check."""

    def execute(self, sources: SearchSources, request: SearchRequest) -> dict:
        if request.operation != "text_search" or not request.expected_revisions:
            return {"error": {"code": "pinned_text_required",
                              "message": "Use text search with nonempty expected_revisions."}}

        selected = _PinnedSources(sources, request)
        outcome = StandardSearchProvider().execute(selected, request)
        if outcome["status"] == "complete" and selected.pending:
            outcome["status"] = "unavailable"
        if outcome["status"] != "complete":
            outcome["results"] = []
        return outcome
