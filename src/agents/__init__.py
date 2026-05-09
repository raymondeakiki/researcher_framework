"""Agent factory functions for the AI Researcher Framework."""

from src.agents.orchestrator import create_orchestrator
from src.agents.retrieval_agent import create_retrieval_agent
from src.agents.analysis_agent import create_analysis_agent
from src.agents.critique_agent import create_critique_agent
from src.agents.synthesis_agent import create_synthesis_agent
from src.agents.citation_agent import create_citation_agent

__all__ = [
    "create_orchestrator",
    "create_retrieval_agent",
    "create_analysis_agent",
    "create_critique_agent",
    "create_synthesis_agent",
    "create_citation_agent",
]
