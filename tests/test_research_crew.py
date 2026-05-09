"""
test_research_crew.py — Unit Tests for the AI Researcher Framework

Organized by module:
  - TestArxivSearchTool       : ArXiv search tool behaviour
  - TestSemanticScholarTool   : Semantic Scholar tool with mocked HTTP
  - TestCitationFormatterTool : Citation style templates
  - TestDOIValidatorTool      : DOI extraction and live-check mocking
  - TestIntegrityReport       : Pydantic model validation and helpers
  - TestIntegrityExtraction   : Score parsing from Critique Agent text output
  - TestResearchTasks         : Task creation and context wiring
  - TestResearchCrewFilenaming: Filename sanitization logic
  - TestResearchCrewRun       : run() returns (str, IntegrityReport) tuple

Run with:
    pytest tests/ -v
    pytest tests/ -v -k "TestIntegrity"
"""

import re
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest


# ── ArXiv Search Tool ─────────────────────────────────────────────────────────


class TestArxivSearchTool:
    """Tests for the ArXiv academic search tool."""

    def test_tool_has_correct_metadata(self):
        from src.tools.search_tools import ArxivSearchTool
        tool = ArxivSearchTool()
        assert "ArXiv" in tool.name
        assert len(tool.description) > 30

    def test_graceful_degradation_when_arxiv_not_installed(self):
        with patch("src.tools.search_tools._ARXIV_AVAILABLE", False):
            from src.tools.search_tools import ArxivSearchTool
            tool = ArxivSearchTool()
            result = tool._run(query="machine learning")
        assert "not installed" in result.lower()

    def test_returns_formatted_markdown(self):
        """ArXiv search with mocked arxiv module returns Markdown results."""
        import sys
        mock_arxiv = MagicMock()
        mock_paper = MagicMock()
        mock_paper.title = "Advances in Solid-State Batteries"
        author1 = MagicMock(); author1.name = "Alice Chen"
        author2 = MagicMock(); author2.name = "Bob Kim"
        mock_paper.authors = [author1, author2]
        mock_paper.published = MagicMock()
        mock_paper.published.date.return_value = "2024-06-01"
        mock_paper.summary = "This paper reviews recent advances."
        mock_paper.entry_id = "https://arxiv.org/abs/2406.00001"
        mock_paper.doi = "10.1234/ssb2024"
        mock_paper.categories = ["cond-mat.mtrl-sci"]

        mock_client = MagicMock()
        mock_client.results.return_value = [mock_paper]
        mock_arxiv.Client.return_value = mock_client
        mock_arxiv.Search.return_value = MagicMock()
        mock_arxiv.SortCriterion.Relevance = "relevance"

        import src.tools.search_tools as st
        original_arxiv = sys.modules.get("arxiv")
        original_available = st._ARXIV_AVAILABLE
        try:
            sys.modules["arxiv"] = mock_arxiv
            st.arxiv = mock_arxiv
            st._ARXIV_AVAILABLE = True
            tool = st.ArxivSearchTool()
            result = tool._run(query="solid-state battery", max_results=1)
            assert "Advances in Solid-State Batteries" in result
            assert "2024-06-01" in result
        finally:
            st._ARXIV_AVAILABLE = original_available
            if original_arxiv is None:
                sys.modules.pop("arxiv", None)
            else:
                sys.modules["arxiv"] = original_arxiv

    def test_empty_results_message(self):
        """ArXiv search returning no results gives a clear message."""
        import sys
        mock_arxiv = MagicMock()
        mock_client = MagicMock()
        mock_client.results.return_value = []
        mock_arxiv.Client.return_value = mock_client
        mock_arxiv.Search.return_value = MagicMock()
        mock_arxiv.SortCriterion.Relevance = "relevance"

        import src.tools.search_tools as st
        original_arxiv = sys.modules.get("arxiv")
        original_available = st._ARXIV_AVAILABLE
        try:
            sys.modules["arxiv"] = mock_arxiv
            st.arxiv = mock_arxiv
            st._ARXIV_AVAILABLE = True
            tool = st.ArxivSearchTool()
            result = tool._run(query="zzz_unlikely_topic_99999")
            assert "No papers found" in result
        finally:
            st._ARXIV_AVAILABLE = original_available
            if original_arxiv is None:
                sys.modules.pop("arxiv", None)
            else:
                sys.modules["arxiv"] = original_arxiv


# ── Semantic Scholar Tool ─────────────────────────────────────────────────────


class TestSemanticScholarTool:

    def test_tool_has_correct_metadata(self):
        from src.tools.search_tools import SemanticScholarTool
        tool = SemanticScholarTool()
        assert "Semantic Scholar" in tool.name
        assert len(tool.description) > 30

    @patch("requests.get")
    def test_successful_search_formats_output(self, mock_get):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [{
                "title": "Quantum Computing for Cryptography",
                "authors": [{"name": "Diana Ortiz"}, {"name": "Evan Blake"}],
                "year": 2024,
                "abstract": "We study RSA encryption.",
                "url": "https://www.semanticscholar.org/paper/abc123",
                "externalIds": {"DOI": "10.1234/qc2024"},
                "citationCount": 87,
                "publicationVenue": {"name": "IEEE Transactions"},
            }]
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        from src.tools.search_tools import SemanticScholarTool
        tool = SemanticScholarTool()
        result = tool._run(query="quantum computing cryptography")

        assert "Quantum Computing for Cryptography" in result
        assert "Diana Ortiz" in result
        assert "https://doi.org/10.1234/qc2024" in result

    @patch("requests.get")
    def test_empty_results_handled_gracefully(self, mock_get):
        mock_response = MagicMock()
        mock_response.json.return_value = {"data": []}
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        from src.tools.search_tools import SemanticScholarTool
        tool = SemanticScholarTool()
        result = tool._run(query="nonexistent_topic_xyz")
        assert "No papers found" in result

    @patch("requests.get", side_effect=__import__("requests").Timeout)
    def test_timeout_returns_message(self, _):
        from src.tools.search_tools import SemanticScholarTool
        tool = SemanticScholarTool()
        result = tool._run(query="neural networks")
        assert "timed out" in result.lower()

    @patch("requests.get")
    def test_missing_abstract_handled(self, mock_get):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [{
                "title": "A Paper Without Abstract",
                "authors": [],
                "year": 2023,
                "abstract": None,
                "url": "https://example.com",
                "externalIds": None,
                "citationCount": 0,
                "publicationVenue": None,
            }]
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        from src.tools.search_tools import SemanticScholarTool
        tool = SemanticScholarTool()
        result = tool._run(query="test query")
        assert "A Paper Without Abstract" in result
        assert "No abstract available" in result


# ── Citation Formatter Tool ───────────────────────────────────────────────────


class TestCitationFormatterTool:

    def test_apa_style_returns_guide(self):
        from src.tools.citation_tools import CitationFormatterTool
        tool = CitationFormatterTool()
        result = tool._run(raw_references="Smith, J. (2024). AI in medicine.", style="APA")
        assert "APA" in result
        assert "DOI" in result
        assert "Smith" in result

    def test_ieee_style_returns_guide(self):
        from src.tools.citation_tools import CitationFormatterTool
        tool = CitationFormatterTool()
        result = tool._run(raw_references="Some reference here", style="IEEE")
        assert "IEEE" in result

    def test_mla_style_returns_guide(self):
        from src.tools.citation_tools import CitationFormatterTool
        tool = CitationFormatterTool()
        result = tool._run(raw_references="Some reference here", style="MLA")
        assert "MLA" in result

    def test_case_insensitive_style_input(self):
        from src.tools.citation_tools import CitationFormatterTool
        tool = CitationFormatterTool()
        assert "APA" in tool._run(raw_references="ref", style="apa")
        assert "APA" in tool._run(raw_references="ref", style="APA")

    def test_unsupported_style_returns_error(self):
        from src.tools.citation_tools import CitationFormatterTool
        tool = CitationFormatterTool()
        result = tool._run(raw_references="Some ref", style="OXFORD")
        assert "Unsupported" in result
        assert "OXFORD" in result


# ── DOI Validator Tool ────────────────────────────────────────────────────────


class TestDOIValidatorTool:
    """Tests for the live DOI verification tool."""

    def test_tool_has_correct_metadata(self):
        from src.tools.doi_validator import DOIValidatorTool
        tool = DOIValidatorTool()
        assert "DOI" in tool.name
        assert len(tool.description) > 30

    def test_no_dois_found_returns_helpful_message(self):
        from src.tools.doi_validator import DOIValidatorTool
        tool = DOIValidatorTool()
        result = tool._run(text="This text contains no DOIs at all.")
        assert "No DOIs found" in result

    def test_extracts_dois_from_text(self):
        from src.tools.doi_validator import DOIValidatorTool
        tool = DOIValidatorTool()
        dois = tool._extract_dois(
            "See https://doi.org/10.1234/abc and 10.5678/xyz for details."
        )
        assert "10.1234/abc" in dois
        assert "10.5678/xyz" in dois

    def test_deduplicates_dois(self):
        from src.tools.doi_validator import DOIValidatorTool
        tool = DOIValidatorTool()
        dois = tool._extract_dois("10.1234/abc and again 10.1234/abc")
        assert dois.count("10.1234/abc") == 1

    @patch("requests.head")
    def test_valid_doi_classified_correctly(self, mock_head):
        mock_head.return_value = MagicMock(status_code=200)
        from src.tools.doi_validator import DOIValidatorTool
        tool = DOIValidatorTool()
        assert tool._check_doi("10.1234/valid") == "valid"

    @patch("requests.head")
    def test_invalid_doi_classified_correctly(self, mock_head):
        mock_head.return_value = MagicMock(status_code=404)
        from src.tools.doi_validator import DOIValidatorTool
        tool = DOIValidatorTool()
        assert tool._check_doi("10.9999/fake-doi") == "invalid"

    @patch("requests.head", side_effect=__import__("requests").Timeout)
    def test_timeout_classified_as_unresolvable(self, _):
        from src.tools.doi_validator import DOIValidatorTool
        tool = DOIValidatorTool()
        assert tool._check_doi("10.1234/timeout") == "unresolvable"

    @patch("requests.head")
    def test_full_run_shows_pass_when_all_valid(self, mock_head):
        mock_head.return_value = MagicMock(status_code=200)
        from src.tools.doi_validator import DOIValidatorTool
        tool = DOIValidatorTool()
        result = tool._run(text="Reference: 10.1234/good")
        assert "PASS" in result

    @patch("requests.head")
    def test_full_run_shows_fail_when_invalid_dois(self, mock_head):
        mock_head.return_value = MagicMock(status_code=404)
        from src.tools.doi_validator import DOIValidatorTool
        tool = DOIValidatorTool()
        result = tool._run(text="Fake reference: 10.9999/hallucinated")
        assert "FAIL" in result
        assert "POTENTIAL HALLUCINATIONS" in result


# ── IntegrityReport Pydantic Model ────────────────────────────────────────────


class TestIntegrityReport:
    """Tests for the structured IntegrityReport Pydantic model."""

    def test_valid_report_instantiates(self):
        from src.models.critique_models import IntegrityReport, CritiqueVerdict
        report = IntegrityReport(
            score=85,
            verdict=CritiqueVerdict.APPROVED,
            verified_claims=[],
            medium_confidence_claims=[],
            flagged_issues=[],
            recommendation="Proceed to synthesis.",
        )
        assert report.score == 85
        assert report.verdict == CritiqueVerdict.APPROVED

    def test_score_below_zero_rejected(self):
        from src.models.critique_models import IntegrityReport, CritiqueVerdict
        with pytest.raises(Exception):
            IntegrityReport(
                score=-1,
                verdict=CritiqueVerdict.APPROVED,
                verified_claims=[],
                medium_confidence_claims=[],
                flagged_issues=[],
                recommendation="test",
            )

    def test_score_above_100_rejected(self):
        from src.models.critique_models import IntegrityReport, CritiqueVerdict
        with pytest.raises(Exception):
            IntegrityReport(
                score=101,
                verdict=CritiqueVerdict.APPROVED,
                verified_claims=[],
                medium_confidence_claims=[],
                flagged_issues=[],
                recommendation="test",
            )

    def test_score_label_excellent(self):
        from src.models.critique_models import IntegrityReport, CritiqueVerdict
        r = IntegrityReport(score=90, verdict=CritiqueVerdict.APPROVED,
                            verified_claims=[], medium_confidence_claims=[],
                            flagged_issues=[], recommendation="ok")
        assert r.score_label() == "Excellent"

    def test_score_label_good(self):
        from src.models.critique_models import IntegrityReport, CritiqueVerdict
        r = IntegrityReport(score=75, verdict=CritiqueVerdict.APPROVED,
                            verified_claims=[], medium_confidence_claims=[],
                            flagged_issues=[], recommendation="ok")
        assert r.score_label() == "Good"

    def test_score_label_poor(self):
        from src.models.critique_models import IntegrityReport, CritiqueVerdict
        r = IntegrityReport(score=40, verdict=CritiqueVerdict.NEEDS_MAJOR_REVISION,
                            verified_claims=[], medium_confidence_claims=[],
                            flagged_issues=[], recommendation="revise heavily")
        assert r.score_label() == "Poor"

    def test_to_markdown_contains_score(self):
        from src.models.critique_models import IntegrityReport, CritiqueVerdict
        r = IntegrityReport(score=88, verdict=CritiqueVerdict.APPROVED,
                            verified_claims=[], medium_confidence_claims=[],
                            flagged_issues=[], recommendation="Good to go.")
        md = r.to_markdown()
        assert "88/100" in md
        assert "APPROVED" in md

    def test_flagged_issue_appears_in_markdown(self):
        from src.models.critique_models import (
            IntegrityReport, CritiqueVerdict, FlaggedIssue, IssueSeverity
        )
        issue = FlaggedIssue(
            issue="Claim not backed by cited source",
            severity=IssueSeverity.HIGH,
            fix="Add citation or remove claim.",
        )
        r = IntegrityReport(
            score=60, verdict=CritiqueVerdict.NEEDS_MINOR_REVISION,
            verified_claims=[], medium_confidence_claims=[],
            flagged_issues=[issue], recommendation="Fix citations.",
        )
        md = r.to_markdown()
        assert "Claim not backed" in md
        assert "HIGH" in md


# ── Integrity Score Extraction ────────────────────────────────────────────────


class TestIntegrityExtraction:
    """Tests for _extract_integrity_report — the score parsing logic."""

    def _make_crew(self):
        """Instantiate ResearchCrew without touching YAML or API keys."""
        with patch("src.crew.research_crew.ResearchCrew._load_yaml", return_value={}), \
             patch("src.crew.research_crew.ResearchCrew._setup_tools"):
            from src.crew.research_crew import ResearchCrew
            crew = ResearchCrew.__new__(ResearchCrew)
            crew.topic = "test"
            crew.model = "gpt-4o"
            crew.verbose = False
            crew.progress_callback = None
            crew.integrity_report = None
            return crew

    def test_extracts_score_from_markdown_text(self):
        crew = self._make_crew()
        text = (
            "## Validation Summary\n"
            "- **Overall Integrity Score:** 87/100\n"
            "- **Verdict:** APPROVED\n"
            "## Final Recommendation\nProceed to synthesis.\n"
        )
        report = crew._extract_integrity_report(text)
        assert report.score == 87

    def test_extracts_needs_major_revision_verdict(self):
        crew = self._make_crew()
        text = "Overall Integrity Score: 42/100\nNEEDS_MAJOR_REVISION\nRecommendation: Revise extensively."
        report = crew._extract_integrity_report(text)
        from src.models.critique_models import CritiqueVerdict
        assert report.verdict == CritiqueVerdict.NEEDS_MAJOR_REVISION

    def test_extracts_needs_minor_revision_verdict(self):
        crew = self._make_crew()
        text = "Integrity Score: 74/100\nNEEDS_MINOR_REVISION\nRecommendation: Small fixes needed."
        report = crew._extract_integrity_report(text)
        from src.models.critique_models import CritiqueVerdict
        assert report.verdict == CritiqueVerdict.NEEDS_MINOR_REVISION

    def test_falls_back_to_default_score_when_no_score_found(self):
        crew = self._make_crew()
        report = crew._extract_integrity_report("No score information here at all.")
        # Should not raise; should return a valid IntegrityReport
        assert 0 <= report.score <= 100

    def test_score_clamped_within_bounds(self):
        crew = self._make_crew()
        # Even if regex somehow extracts an out-of-range number, clamp it
        text = "Overall Integrity Score: 999/100"
        report = crew._extract_integrity_report(text)
        assert 0 <= report.score <= 100

    def test_returns_integrity_report_instance(self):
        from src.models.critique_models import IntegrityReport
        crew = self._make_crew()
        report = crew._extract_integrity_report("Integrity Score: 80/100\nAPPROVED")
        assert isinstance(report, IntegrityReport)


# ── Research Tasks ────────────────────────────────────────────────────────────


class TestResearchTasks:

    def _make_mock_config(self) -> dict:
        return {
            "decompose_research_goal": {
                "description": "Analyze {topic}",
                "expected_output": "A JSON research plan",
            },
            "gather_research_materials": {
                "description": "Gather sources for {topic}",
                "expected_output": "An annotated bibliography",
            },
            "analyze_research_materials": {
                "description": "Analyze sources on {topic}",
                "expected_output": "An analytical report",
            },
            "validate_and_critique": {
                "description": "Validate analysis of {topic}",
                "expected_output": "A validation report",
            },
            "write_final_report": {
                "description": "Write report on {topic}",
                "expected_output": "A Markdown report",
            },
            "format_citations_and_finalize": {
                "description": "Format citations for {topic}",
                "expected_output": "A finalized report",
            },
        }

    def test_decompose_task_interpolates_topic(self):
        from src.tasks.research_tasks import create_decompose_task
        mock_agent = MagicMock()
        task = create_decompose_task(self._make_mock_config(), mock_agent, "solid-state batteries")
        assert "solid-state batteries" in task.description

    def test_retrieval_task_accepts_context(self):
        from src.tasks.research_tasks import create_decompose_task, create_retrieval_task
        mock_agent = MagicMock()
        config = self._make_mock_config()
        t1 = create_decompose_task(config, mock_agent, "batteries")
        t2 = create_retrieval_task(config, mock_agent, "batteries", context=[t1])
        assert t1 in t2.context

    def test_all_six_tasks_are_created(self):
        from crewai import Task
        from src.tasks.research_tasks import (
            create_decompose_task, create_retrieval_task, create_analysis_task,
            create_critique_task, create_synthesis_task, create_citation_task,
        )
        mock_agent = MagicMock()
        config = self._make_mock_config()
        topic = "quantum computing"

        t1 = create_decompose_task(config, mock_agent, topic)
        t2 = create_retrieval_task(config, mock_agent, topic, [t1])
        t3 = create_analysis_task(config, mock_agent, topic, [t1, t2])
        t4 = create_critique_task(config, mock_agent, topic, [t2, t3])
        t5 = create_synthesis_task(config, mock_agent, topic, [t1, t2, t3, t4])
        t6 = create_citation_task(config, mock_agent, topic, [t2, t5])

        for task in [t1, t2, t3, t4, t5, t6]:
            assert isinstance(task, Task)


# ── Research Crew: run() returns tuple ───────────────────────────────────────


class TestResearchCrewRun:
    """Tests that run() returns (str, IntegrityReport) — not a bare string."""

    def _make_crew_with_mocked_run(self):
        """
        Build a ResearchCrew where the CrewAI Crew.kickoff() is fully mocked
        so we can test our wrapper logic without hitting any LLM.
        """
        with patch("src.crew.research_crew.ResearchCrew._load_yaml", return_value={}), \
             patch("src.crew.research_crew.ResearchCrew._setup_tools"):
            from src.crew.research_crew import ResearchCrew
            crew = ResearchCrew.__new__(ResearchCrew)
            crew.topic = "test topic"
            crew.model = "gpt-4o"
            crew.verbose = False
            crew.progress_callback = None
            crew.integrity_report = None
            # Attach stub tools
            crew.arxiv_tool = MagicMock()
            crew.semantic_scholar_tool = MagicMock()
            crew.citation_tool = MagicMock()
            crew.doi_validator_tool = MagicMock()
            crew.web_search_tool = None
            crew._agents_config = {k: {} for k in [
                "orchestrator", "retrieval_agent", "analysis_agent",
                "critique_agent", "synthesis_agent", "citation_agent"
            ]}
            crew._tasks_config = {k: {"description": "do {topic}", "expected_output": "x"} for k in [
                "decompose_research_goal", "gather_research_materials",
                "analyze_research_materials", "validate_and_critique",
                "write_final_report", "format_citations_and_finalize",
            ]}
            return crew

    @patch("src.crew.research_crew.create_orchestrator", return_value=MagicMock())
    @patch("src.crew.research_crew.create_retrieval_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_analysis_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_critique_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_synthesis_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_citation_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.Crew")
    def test_run_returns_tuple(self, mock_crew_cls, *agent_mocks):
        """run() must return (str, IntegrityReport), not a bare string."""
        from src.models.critique_models import IntegrityReport

        mock_result = MagicMock()
        mock_result.raw = "# Final Report\n\nThis is the report."
        mock_crew_instance = MagicMock()
        mock_crew_instance.kickoff.return_value = mock_result
        mock_crew_cls.return_value = mock_crew_instance

        crew = self._make_crew_with_mocked_run()

        with patch("src.crew.research_crew.ResearchCrew._save_report", return_value=Path("/tmp/test.md")):
            result = crew.run(output_dir=Path("/tmp"))

        assert isinstance(result, tuple), "run() must return a tuple"
        assert len(result) == 2, "run() must return exactly 2 values"
        report, integrity = result
        assert isinstance(report, str), "First element must be the report string"
        assert isinstance(integrity, IntegrityReport), "Second element must be an IntegrityReport"

    @patch("src.crew.research_crew.create_orchestrator", return_value=MagicMock())
    @patch("src.crew.research_crew.create_retrieval_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_analysis_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_critique_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_synthesis_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_citation_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.Crew")
    def test_run_report_is_nonempty_string(self, mock_crew_cls, *agent_mocks):
        """The report string returned should contain the LLM output."""
        mock_result = MagicMock()
        mock_result.raw = "# My Research Report\n\nSome content here."
        mock_crew_instance = MagicMock()
        mock_crew_instance.kickoff.return_value = mock_result
        mock_crew_cls.return_value = mock_crew_instance

        crew = self._make_crew_with_mocked_run()
        with patch("src.crew.research_crew.ResearchCrew._save_report", return_value=Path("/tmp/test.md")):
            report, _ = crew.run(output_dir=Path("/tmp"))

        assert "My Research Report" in report

    @patch("src.crew.research_crew.create_orchestrator", return_value=MagicMock())
    @patch("src.crew.research_crew.create_retrieval_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_analysis_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_critique_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_synthesis_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.create_citation_agent", return_value=MagicMock())
    @patch("src.crew.research_crew.Crew")
    def test_run_integrity_score_in_valid_range(self, mock_crew_cls, *agent_mocks):
        """The integrity score should always be 0–100."""
        mock_result = MagicMock()
        mock_result.raw = "Report content. Integrity Score: 83/100. APPROVED."
        mock_crew_instance = MagicMock()
        mock_crew_instance.kickoff.return_value = mock_result
        mock_crew_cls.return_value = mock_crew_instance

        crew = self._make_crew_with_mocked_run()
        with patch("src.crew.research_crew.ResearchCrew._save_report", return_value=Path("/tmp/test.md")):
            _, integrity = crew.run(output_dir=Path("/tmp"))

        assert 0 <= integrity.score <= 100

    def test_progress_callback_is_called(self):
        """progress_callback should be invoked during the pipeline."""
        calls = []

        def cb(stage, message):
            calls.append(stage)

        with patch("src.crew.research_crew.ResearchCrew._load_yaml", return_value={}), \
             patch("src.crew.research_crew.ResearchCrew._setup_tools"):
            from src.crew.research_crew import ResearchCrew
            crew = ResearchCrew.__new__(ResearchCrew)
            crew.topic = "test"
            crew.model = "gpt-4o"
            crew.verbose = False
            crew.progress_callback = cb
            crew.integrity_report = None

        crew._notify("init", "starting")
        crew._notify("retrieve", "fetching")

        assert "init" in calls
        assert "retrieve" in calls


# ── Research Crew: Filename Sanitization ──────────────────────────────────────


class TestResearchCrewFilenaming:

    @staticmethod
    def _sanitize(topic: str) -> str:
        safe = re.sub(r"[^\w\s-]", "", topic.lower())
        safe = re.sub(r"[\s-]+", "_", safe).strip("_")[:50]
        return safe

    def test_simple_topic(self):
        assert self._sanitize("solid-state batteries") == "solid_state_batteries"

    def test_topic_with_special_chars(self):
        result = self._sanitize("CRISPR: Gene Editing (2024)!")
        assert all(c in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in result)

    def test_long_topic_is_truncated(self):
        assert len(self._sanitize("a " * 40)) <= 50

    def test_empty_topic_does_not_crash(self):
        assert isinstance(self._sanitize(""), str)
