"""
analysis_agent.py — Research Analysis & Reasoning Agent

Responsibilities:
  - Reads all papers collected by the Retrieval Agent
  - Extracts dominant methodologies, key findings, and quantitative results
  - Identifies areas of consensus and active scientific debates
  - Surfaces cross-cutting themes that span multiple sub-topics
  - Highlights the top research gaps and open questions
  - Annotates every major claim with [Source: Author, Year]

No external tools are needed — this agent operates purely through
structured reasoning on the documents provided as context.
"""

from crewai import Agent


def create_analysis_agent(config: dict, verbose: bool = True) -> Agent:
    """
    Factory function for the Analysis (Reasoning) agent.

    Args:
        config: Agent configuration dict from agents.yaml
        verbose: Whether to print step-by-step agent reasoning

    Returns:
        A configured CrewAI Agent specialized in research analysis
    """
    return Agent(
        role=config["role"],
        goal=config["goal"],
        backstory=config["backstory"],
        verbose=verbose,
        allow_delegation=False,
        max_iter=4,
        max_rpm=10,
    )
