"""Task factory functions for the AI Researcher Framework."""

from src.tasks.research_tasks import (
    create_decompose_task,
    create_retrieval_task,
    create_analysis_task,
    create_critique_task,
    create_synthesis_task,
    create_citation_task,
)

__all__ = [
    "create_decompose_task",
    "create_retrieval_task",
    "create_analysis_task",
    "create_critique_task",
    "create_synthesis_task",
    "create_citation_task",
]
