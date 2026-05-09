"""
synthesis_agent.py — Research Synthesis & Scientific Writer Agent

Responsibilities:
  - Consolidates all validated findings from prior agents into a single document
  - Writes a structured 7-section academic report (1800–2500 words)
  - Maintains in-text citations throughout
  - Ensures logical narrative flow from Introduction through Conclusion
  - Writes for both expert and informed non-expert audiences

Receives as context: the research plan, bibliography, analysis report,
and critique/validation report.
"""

from crewai import Agent


def create_synthesis_agent(config: dict, verbose: bool = True) -> Agent:
    """
    Factory function for the Synthesis (Report Writer) agent.

    Args:
        config: Agent configuration dict from agents.yaml
        verbose: Whether to print step-by-step agent reasoning

    Returns:
        A configured CrewAI Agent specialized in academic writing
    """
    return Agent(
        role=config["role"],
        goal=config["goal"],
        backstory=config["backstory"],
        verbose=verbose,
        allow_delegation=False,
        max_iter=5,  # Extra iterations for writing quality
        max_rpm=10,
    )
