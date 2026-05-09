"""
citation_agent.py — Citation & Bibliography Manager Agent

Responsibilities:
  - Scans the draft report and converts [Author, Year] references to [N] numbers
  - Builds a complete, numbered reference list in APA 7th edition format
  - Verifies every in-text [N] citation has a matching References entry
  - Adds DOI hyperlinks (https://doi.org/...) for all available papers
  - Adds a professional YAML front-matter metadata header to the final document
  - Delivers the polished, publication-ready final report

Equipped with the CitationFormatterTool for style-specific formatting guidance.
"""

from typing import List

from crewai import Agent

try:
    from crewai.tools import BaseTool
except ImportError:
    from crewai import BaseTool


def create_citation_agent(
    config: dict,
    tools: List[BaseTool],
    verbose: bool = True,
) -> Agent:
    """
    Factory function for the Citation (Bibliography) agent.

    Args:
        config: Agent configuration dict from agents.yaml
        tools:  List of citation tools (CitationFormatterTool)
        verbose: Whether to print step-by-step agent reasoning

    Returns:
        A configured CrewAI Agent specialized in citation management
    """
    return Agent(
        role=config["role"],
        goal=config["goal"],
        backstory=config["backstory"],
        tools=tools,
        verbose=verbose,
        allow_delegation=False,
        max_iter=3,
        max_rpm=10,
    )
