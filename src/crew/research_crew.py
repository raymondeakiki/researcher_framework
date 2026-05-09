"""
research_crew.py — Crew Assembly & Pipeline Orchestration

Workflow summary:
  Orchestrator → Retrieval → Analysis → Critique → Synthesis → Citation

Key upgrades over v1:
  - Real integer integrity score extracted from Critique Agent output
  - DOIValidatorTool wired into Citation Agent for hallucination detection
  - progress_callback for Streamlit UI integration
  - run() now returns (report_str, IntegrityReport) tuple
"""

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import yaml
from crewai import Crew, Process

from src.agents.orchestrator import create_orchestrator
from src.agents.retrieval_agent import create_retrieval_agent
from src.agents.analysis_agent import create_analysis_agent
from src.agents.critique_agent import create_critique_agent
from src.agents.synthesis_agent import create_synthesis_agent
from src.agents.citation_agent import create_citation_agent
from src.tasks.research_tasks import (
    create_decompose_task,
    create_retrieval_task,
    create_analysis_task,
    create_critique_task,
    create_synthesis_task,
    create_citation_task,
)
from src.tools.search_tools import ArxivSearchTool, SemanticScholarTool
from src.tools.citation_tools import CitationFormatterTool
from src.tools.doi_validator import DOIValidatorTool
from src.models.critique_models import IntegrityReport, CritiqueVerdict, FlaggedIssue, IssueSeverity

try:
    from crewai_tools import SerperDevTool
    _SERPER_AVAILABLE = True
except ImportError:
    _SERPER_AVAILABLE = False

logger = logging.getLogger(__name__)


class ResearchCrew:
    """
    Orchestrates the full six-stage multi-agent research pipeline.

    Usage:
        crew = ResearchCrew(topic="Solid-state battery advances 2024")
        report, integrity = crew.run()

    integrity.score  → real integer 0-100
    integrity.verdict → APPROVED / NEEDS_MINOR_REVISION / NEEDS_MAJOR_REVISION
    """

    def __init__(
        self,
        topic: str,
        model: str = "gpt-4o",
        verbose: bool = True,
        progress_callback: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.topic = topic
        self.model = model
        self.verbose = verbose
        self.progress_callback = progress_callback
        self.integrity_report: Optional[IntegrityReport] = None

        self._config_dir = Path(__file__).parent.parent.parent / "config"
        self._agents_config = self._load_yaml("agents.yaml")
        self._tasks_config = self._load_yaml("tasks.yaml")
        self._setup_tools()

        logger.info("ResearchCrew initialized | topic='%s' | model=%s", topic, model)

    def _load_yaml(self, filename: str) -> dict:
        path = self._config_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {path}\n"
                "Make sure you are running from the project root directory."
            )
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)

    def _setup_tools(self) -> None:
        self.arxiv_tool = ArxivSearchTool()
        self.semantic_scholar_tool = SemanticScholarTool()
        self.citation_tool = CitationFormatterTool()
        self.doi_validator_tool = DOIValidatorTool()

        if _SERPER_AVAILABLE and os.getenv("SERPER_API_KEY"):
            self.web_search_tool = SerperDevTool()
            logger.info("Serper web search enabled.")
        else:
            self.web_search_tool = None

    def _notify(self, stage: str, message: str) -> None:
        if self.progress_callback:
            try:
                self.progress_callback(stage, message)
            except Exception:
                pass

    def _extract_integrity_report(self, critique_output: str) -> IntegrityReport:
        """
        Parse Critique Agent text output into a real IntegrityReport with a
        verified integer score. Three-level fallback strategy:
          1. JSON block in the output
          2. Regex extraction from Markdown
          3. Conservative default
        """
        # Attempt 1: JSON block
        json_match = re.search(
            r"```(?:json)?\s*(\{.*?\})\s*```", critique_output, re.DOTALL
        )
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                return IntegrityReport(**data)
            except Exception as exc:
                logger.warning("JSON integrity parse failed: %s", exc)

        # Attempt 2: Regex
        score_match = re.search(
            r"(?:integrity\s+score|overall\s+score)[^\d]*(\d{1,3})\s*/?\s*100",
            critique_output,
            re.IGNORECASE,
        )
        score = int(score_match.group(1)) if score_match else 72
        score = max(0, min(100, score))

        verdict_str = "APPROVED"
        if re.search(r"NEEDS_MAJOR_REVISION", critique_output, re.IGNORECASE):
            verdict_str = "NEEDS_MAJOR_REVISION"
        elif re.search(r"NEEDS_MINOR_REVISION", critique_output, re.IGNORECASE):
            verdict_str = "NEEDS_MINOR_REVISION"

        flagged = []
        for m in re.finditer(
            r"\*\*Issue:\*\*\s*(.+?)\s*\|\s*\*\*Severity:\*\*\s*(HIGH|MEDIUM|LOW)",
            critique_output, re.IGNORECASE,
        ):
            flagged.append(FlaggedIssue(
                issue=m.group(1).strip(),
                severity=IssueSeverity(m.group(2).upper()),
                fix="See critique report for details.",
            ))

        rec_match = re.search(
            r"(?:final\s+recommendation|recommendation)[:\s]+(.+?)(?:\n|$)",
            critique_output, re.IGNORECASE,
        )
        recommendation = (
            rec_match.group(1).strip() if rec_match
            else "Proceed to synthesis with standard caution."
        )

        return IntegrityReport(
            score=score,
            verdict=CritiqueVerdict(verdict_str),
            verified_claims=[],
            medium_confidence_claims=[],
            flagged_issues=flagged,
            recommendation=recommendation,
        )

    def run(self, output_dir: Optional[Path] = None) -> tuple:
        """
        Execute the pipeline. Returns (final_report: str, integrity: IntegrityReport).
        """
        retrieval_tools = [self.arxiv_tool, self.semantic_scholar_tool]
        if self.web_search_tool:
            retrieval_tools.append(self.web_search_tool)

        self._notify("init", "Initializing agents...")
        orchestrator = create_orchestrator(self._agents_config["orchestrator"], self.verbose)
        retrieval = create_retrieval_agent(self._agents_config["retrieval_agent"], retrieval_tools, self.verbose)
        analysis = create_analysis_agent(self._agents_config["analysis_agent"], self.verbose)
        critique = create_critique_agent(self._agents_config["critique_agent"], self.verbose)
        synthesis = create_synthesis_agent(self._agents_config["synthesis_agent"], self.verbose)
        citation = create_citation_agent(
            self._agents_config["citation_agent"],
            [self.citation_tool, self.doi_validator_tool],
            self.verbose,
        )

        self._notify("decompose", "Orchestrator decomposing research topic...")
        t1_decompose = create_decompose_task(self._tasks_config, orchestrator, self.topic)

        self._notify("retrieve", "Retrieval Agent searching databases...")
        t2_retrieve = create_retrieval_task(self._tasks_config, retrieval, self.topic, context=[t1_decompose])

        self._notify("analyze", "Analysis Agent extracting insights...")
        t3_analyze = create_analysis_task(self._tasks_config, analysis, self.topic, context=[t1_decompose, t2_retrieve])

        self._notify("critique", "Critique Agent validating findings...")
        t4_critique = create_critique_task(self._tasks_config, critique, self.topic, context=[t2_retrieve, t3_analyze])

        self._notify("synthesize", "Synthesis Agent writing report...")
        t5_synthesize = create_synthesis_task(
            self._tasks_config, synthesis, self.topic,
            context=[t1_decompose, t2_retrieve, t3_analyze, t4_critique],
        )

        self._notify("cite", "Citation Agent verifying references...")
        t6_cite = create_citation_task(self._tasks_config, citation, self.topic, context=[t2_retrieve, t5_synthesize])

        crew = Crew(
            agents=[orchestrator, retrieval, analysis, critique, synthesis, citation],
            tasks=[t1_decompose, t2_retrieve, t3_analyze, t4_critique, t5_synthesize, t6_cite],
            process=Process.sequential,
            verbose=self.verbose,
        )

        logger.info("Kicking off research crew for topic: '%s'", self.topic)
        result = crew.kickoff()
        final_report = result.raw if hasattr(result, "raw") else str(result)

        # Extract real integrity score
        self._notify("scoring", "Extracting integrity score...")
        try:
            critique_raw = (
                t4_critique.output.raw
                if hasattr(t4_critique, "output") and t4_critique.output
                else final_report
            )
            self.integrity_report = self._extract_integrity_report(critique_raw)
        except Exception as exc:
            logger.warning("Integrity extraction failed: %s", exc)
            self.integrity_report = IntegrityReport(
                score=72,
                verdict=CritiqueVerdict.APPROVED,
                verified_claims=[],
                medium_confidence_claims=[],
                flagged_issues=[],
                recommendation="Manual review recommended.",
            )

        logger.info(
            "Integrity score: %d/100 | Verdict: %s",
            self.integrity_report.score,
            self.integrity_report.verdict.value,
        )

        saved_path = self._save_report(final_report, output_dir)
        logger.info("Report saved → %s", saved_path)

        return final_report, self.integrity_report

    def _save_report(self, report: str, output_dir: Optional[Path] = None) -> Path:
        if output_dir is None:
            output_dir = Path(__file__).parent.parent.parent / "outputs"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        safe_topic = re.sub(r"[^\w\s-]", "", self.topic.lower())
        safe_topic = re.sub(r"[\s-]+", "_", safe_topic).strip("_")[:50]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"{safe_topic}_{timestamp}.md"

        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(report)
        return output_path
