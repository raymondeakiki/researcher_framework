"""
research_tasks.py — Task Factory Functions for the AI Researcher Framework

Each function creates a single CrewAI Task for one stage of the research pipeline.
Tasks are linked through the `context` parameter, which passes prior outputs
forward — ensuring each agent builds coherently on the work of its predecessors.

Pipeline order:
  1. decompose  →  Orchestrator breaks down the research topic
  2. retrieve   →  Retrieval Agent gathers academic papers
  3. analyze    →  Analysis Agent extracts insights from papers
  4. critique   →  Critique Agent validates the analysis
  5. synthesize →  Synthesis Agent writes the full report
  6. cite       →  Citation Agent formats references & finalizes
"""

from typing import List, Optional

from crewai import Agent, Task


def create_decompose_task(
    config: dict,
    agent: Agent,
    topic: str,
) -> Task:
    """
    Task 1 — Research Decomposition

    The Orchestrator receives the research topic and produces a structured
    JSON research plan with 4 sub-topics and targeted search queries.

    Args:
        config: Full tasks config dict loaded from tasks.yaml
        agent:  The Orchestrator agent
        topic:  The research topic string

    Returns:
        A CrewAI Task
    """
    return Task(
        description=config["decompose_research_goal"]["description"].format(
            topic=topic
        ),
        expected_output=config["decompose_research_goal"]["expected_output"],
        agent=agent,
    )


def create_retrieval_task(
    config: dict,
    agent: Agent,
    topic: str,
    context: Optional[List[Task]] = None,
) -> Task:
    """
    Task 2 — Literature Retrieval

    The Retrieval Agent searches academic databases for papers relevant
    to each sub-topic in the research plan.

    Args:
        config:  Full tasks config dict from tasks.yaml
        agent:   The Retrieval Agent
        topic:   The research topic string
        context: [Task 1] — the research plan to guide searches

    Returns:
        A CrewAI Task
    """
    return Task(
        description=config["gather_research_materials"]["description"].format(
            topic=topic
        ),
        expected_output=config["gather_research_materials"]["expected_output"],
        agent=agent,
        context=context or [],
    )


def create_analysis_task(
    config: dict,
    agent: Agent,
    topic: str,
    context: Optional[List[Task]] = None,
) -> Task:
    """
    Task 3 — Research Analysis

    The Analysis Agent reads all gathered papers and extracts key findings,
    methodologies, themes, debates, and research gaps.

    Args:
        config:  Full tasks config dict from tasks.yaml
        agent:   The Analysis Agent
        topic:   The research topic string
        context: [Task 1, Task 2] — research plan + bibliography

    Returns:
        A CrewAI Task
    """
    return Task(
        description=config["analyze_research_materials"]["description"].format(
            topic=topic
        ),
        expected_output=config["analyze_research_materials"]["expected_output"],
        agent=agent,
        context=context or [],
    )


def create_critique_task(
    config: dict,
    agent: Agent,
    topic: str,
    context: Optional[List[Task]] = None,
) -> Task:
    """
    Task 4 — Critical Review & Validation

    The Critique Agent peer-reviews the analysis, scores its integrity,
    flags unsupported claims, and issues a verdict.

    Args:
        config:  Full tasks config dict from tasks.yaml
        agent:   The Critique Agent
        topic:   The research topic string
        context: [Task 2, Task 3] — bibliography + analysis report

    Returns:
        A CrewAI Task
    """
    return Task(
        description=config["validate_and_critique"]["description"].format(topic=topic),
        expected_output=config["validate_and_critique"]["expected_output"],
        agent=agent,
        context=context or [],
    )


def create_synthesis_task(
    config: dict,
    agent: Agent,
    topic: str,
    context: Optional[List[Task]] = None,
) -> Task:
    """
    Task 5 — Report Synthesis & Writing

    The Synthesis Agent consolidates all prior outputs into a complete,
    structured academic report (1800–2500 words).

    Args:
        config:  Full tasks config dict from tasks.yaml
        agent:   The Synthesis Agent
        topic:   The research topic string
        context: [Task 1–4] — full pipeline context for maximum coherence

    Returns:
        A CrewAI Task
    """
    return Task(
        description=config["write_final_report"]["description"].format(topic=topic),
        expected_output=config["write_final_report"]["expected_output"],
        agent=agent,
        context=context or [],
    )


def create_citation_task(
    config: dict,
    agent: Agent,
    topic: str,
    context: Optional[List[Task]] = None,
) -> Task:
    """
    Task 6 — Citation Formatting & Finalization

    The Citation Agent converts in-text references to numbered citations,
    builds the APA 7th edition bibliography, and delivers the final report.

    Args:
        config:  Full tasks config dict from tasks.yaml
        agent:   The Citation Agent
        topic:   The research topic string
        context: [Task 2, Task 5] — bibliography + draft report

    Returns:
        A CrewAI Task
    """
    return Task(
        description=config["format_citations_and_finalize"]["description"].format(
            topic=topic
        ),
        expected_output=config["format_citations_and_finalize"]["expected_output"],
        agent=agent,
        context=context or [],
    )
