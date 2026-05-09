"""
orchestrator.py — Orchestrator / Lead Researcher Agent

Responsibilities:
  - Receives the high-level research goal from the user
  - Decomposes it into 4 focused, non-overlapping sub-topics
  - Produces a structured JSON research plan for downstream agents
  - Has delegation authority to coordinate the research team

This agent does not use external tools — it relies on its reasoning
capabilities and extensive academic domain knowledge.
"""

from crewai import Agent


def create_orchestrator(config: dict, verbose: bool = True) -> Agent:
    """
    Factory function for the Orchestrator (Lead Researcher) agent.

    Args:
        config: Agent configuration dict loaded from agents.yaml
                (must contain 'role', 'goal', 'backstory' keys)
        verbose: Whether to print step-by-step agent reasoning

    Returns:
        A configured CrewAI Agent with delegation authority
    """
    return Agent(
        role=config["role"],
        goal=config["goal"],
        backstory=config["backstory"],
        verbose=verbose,
        allow_delegation=True,  # Can assign work to other agents
        max_iter=3,
        max_rpm=10,
    )
