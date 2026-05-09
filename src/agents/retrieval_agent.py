"""
retrieval_agent.py — Research Retrieval & Discovery Agent

Responsibilities:
  - Executes targeted searches across academic databases
  - Uses ArXiv for CS/ML/physics preprints
  - Uses Semantic Scholar for cross-disciplinary literature
  - Uses Serper/web search for recent industry reports (when available)
  - Returns annotated bibliographies organized by sub-topic
"""

from typing import List

from crewai import Agent

try:
    from crewai.tools import BaseTool
except ImportError:
    from crewai import BaseTool


def create_retrieval_agent(
    config: dict,
    tools: List[BaseTool],
    verbose: bool = True,
) -> Agent:
    """
    Factory function for the Retrieval (Search) agent.

    This agent is equipped with academic search tools and focuses exclusively
    on discovering and returning high-quality, relevant literature.

    Args:
        config: Agent configuration dict from agents.yaml
        tools:  List of search tools (ArxivSearchTool, SemanticScholarTool,
                and optionally SerperDevTool)
        verbose: Whether to print step-by-step agent reasoning

    Returns:
        A configured CrewAI Agent with search tool access
    """
    return Agent(
        role=config["role"],
        goal=config["goal"],
        backstory=config["backstory"],
        tools=tools,
        verbose=verbose,
        allow_delegation=False,
        max_iter=6,  # Higher limit to cover multiple sub-topics
        max_rpm=15,
    )
