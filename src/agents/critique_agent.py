"""
critique_agent.py — Critical Reviewer & Fact-Checker Agent

Responsibilities:
  - Acts as an adversarial peer reviewer for the Analysis Agent's output
  - Verifies that all claims are supported by cited evidence
  - Flags potential hallucinations, unsupported generalizations, and logical leaps
  - Identifies internal contradictions between different sections
  - Assigns confidence ratings (HIGH / MEDIUM / LOW) to major findings
  - Produces an overall integrity score (0–100)
  - Issues a verdict: APPROVED / NEEDS_MINOR_REVISION / NEEDS_MAJOR_REVISION

Quality gating: the Synthesis Agent only proceeds with APPROVED or
NEEDS_MINOR_REVISION analyses, ensuring the final report is accurate.
"""

from crewai import Agent


def create_critique_agent(config: dict, verbose: bool = True) -> Agent:
    """
    Factory function for the Critique (Fact-Checker) agent.

    Args:
        config: Agent configuration dict from agents.yaml
        verbose: Whether to print step-by-step agent reasoning

    Returns:
        A configured CrewAI Agent specialized in critical review
    """
    return Agent(
        role=config["role"],
        goal=config["goal"],
        backstory=config["backstory"],
        verbose=verbose,
        allow_delegation=False,
        max_iter=3,
        max_rpm=10,
    )
