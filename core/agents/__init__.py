"""
core/agents — Role-prompted research agents and slash-command query router.
"""

from core.agents.plugins import (
    ComparisonAgent,
    DebateAgent,
    PredictionAgent,
    SummaryAgent,
)
from core.agents.query_router import (
    detect_mentioned_paper,
    detect_mentioned_papers,
    parse_and_route_query,
)
from core.agents.workflow import WorkflowAgent

__all__ = [
    "DebateAgent",
    "ComparisonAgent",
    "SummaryAgent",
    "PredictionAgent",
    "WorkflowAgent",
    "detect_mentioned_paper",
    "detect_mentioned_papers",
    "parse_and_route_query",
]
