"""
memory/workflow_cache.py — Session Cache for Validated Workflow Graphs.

Stores the latest validated workflow JSON payload per paper so follow-up
commands (e.g., "simplify the previous diagram", "expand module X",
"explain node N4") can inspect or refine the existing graph.
"""

from typing import Any


class WorkflowCache:
    """In-memory per-paper workflow graph cache."""

    def __init__(self) -> None:
        self._by_paper: dict[str, dict[str, Any]] = {}
        self._last_paper: str | None = None

    def store(self, paper_id: str, workflow_result: dict[str, Any]) -> None:
        if not paper_id or not workflow_result.get("workflow"):
            return
        self._by_paper[paper_id] = workflow_result
        self._last_paper = paper_id

    def get(self, paper_id: str | None = None) -> dict[str, Any] | None:
        if paper_id and paper_id in self._by_paper:
            return self._by_paper[paper_id]
        if self._last_paper and not paper_id:
            return self._by_paper.get(self._last_paper)
        return None

    def remove(self, paper_id: str) -> None:
        self._by_paper.pop(paper_id, None)
        if self._last_paper == paper_id:
            self._last_paper = next(iter(self._by_paper), None)

    def clear(self) -> None:
        self._by_paper.clear()
        self._last_paper = None
