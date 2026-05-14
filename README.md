# AI Researcher Framework

(https://github.com/raymondeakiki/researcher_framework)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> A **production-grade multi-agent AI system** that automates end-to-end academic research — from topic decomposition to a fully cited, integrity-scored, publication-quality report.

Built with **CrewAI**, **OpenAI GPT-4o**, **ArXiv API**, **Semantic Scholar API**, and a **Streamlit UI**.

---

## Demo

<p align="center">
  <img src="docs/1.png" width="32%" alt="Pipeline Progress" />
  <img src="docs/2.png" width="32%" alt="Integrity Report" />
  <img src="docs/3.png" width="32%" alt="Research Report" />
</p>

**Sample outputs** (real runs, no edits):
- [Neuroscience of psychedelics](examples/the_neuroscience_of_psychedelics_as_therapeutic_ag_20260514_221335.md)
- [Self-Organizing Maps](examples/self_organizing_maps_in_2025_20260514_223936.md)

---

## Architecture

```
Research Topic
      │
      ▼
┌─────────────────────┐
│   ORCHESTRATOR      │  Decomposes topic → structured JSON research plan
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   RETRIEVAL AGENT   │  ArXiv · Semantic Scholar · Serper (optional)
│                     │  → Annotated bibliography (12–20 papers)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   ANALYSIS AGENT    │  Extracts findings, methodologies, research gaps
│                     │  → Deep analytical report with [Author, Year] citations
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   CRITIQUE AGENT    │  Peer-reviews analysis, flags hallucinations
│                     │  → Structured IntegrityReport with real score (0–100)
└──────────┬──────────┘
           │  IntegrityReport(score=91, verdict=APPROVED, flagged_issues=[])
           ▼
┌─────────────────────┐
│   SYNTHESIS AGENT   │  Writes full academic report (1800–2500 words)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   CITATION AGENT    │  Formats APA 7th + validates DOIs via doi.org
│                     │  → Final report with verified references
└─────────────────────┘
           │
           ▼
  📄 outputs/<topic>_<timestamp>.md
```

---

## Key Features

### Real Integrity Scoring
The Critique Agent doesn't just write a review — it produces a **structured `IntegrityReport`** (Pydantic model) with a verified integer score extracted from the LLM output. No more "score: XX/100" buried in text that gets ignored.

```python
report, integrity = crew.run()

print(integrity.score)          # 91
print(integrity.verdict)        # CritiqueVerdict.APPROVED
print(integrity.flagged_issues) # [FlaggedIssue(issue="...", severity=HIGH, fix="...")]
print(integrity.score_label())  # "Excellent"
```

### Live DOI Verification
The Citation Agent uses `DOIValidatorTool` to make live HTTP requests to `doi.org` — any hallucinated DOI that returns 404 is flagged before the report is finalized.

### Streamlit UI
A full web interface with:
- API key entry (no setup files needed)
- Live pipeline progress with stage-by-stage updates
- Integrity score badge (color-coded)
- Rendered Markdown preview + raw source tab
- One-click `.md` download

### YAML-Driven Configuration
All agent personalities and task prompts live in `config/` — customize without touching Python.

---

## Agent Roster

| Agent | Role | Tools |
|---|---|---|
| **Orchestrator** | Decomposes research goal → JSON plan | — |
| **Retrieval Agent** | Discovers academic papers | ArXiv, Semantic Scholar, Serper |
| **Analysis Agent** | Extracts findings & methodologies | — |
| **Critique Agent** | Validates claims, scores integrity | — |
| **Synthesis Agent** | Writes the full structured report | — |
| **Citation Agent** | Formats APA 7th + verifies DOIs | CitationFormatter, **DOIValidator** |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Multi-Agent Framework | [CrewAI](https://crewai.com) >= 0.80 |
| LLM Backend | OpenAI GPT-4o (configurable) |
| Academic Search | ArXiv Python API + Semantic Scholar API (free) |
| Web Search | Serper.dev (optional) |
| DOI Verification | Live HTTP validation via doi.org |
| Structured Output | Pydantic v2 `IntegrityReport` model |
| Web UI | Streamlit |
| CLI | Click + Rich |
| CI | GitHub Actions |
| Python | 3.11+ |

---

## Project Structure

```
ai_researcher_framework/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
│
├── main.py                          # CLI entry point (Click + Rich)
├── app.py                           # Streamlit web UI
│
├── .github/
│   └── workflows/ci.yml             # GitHub Actions CI (pytest + ruff)
│
├── config/
│   ├── agents.yaml                  # Agent roles, goals, backstories
│   └── tasks.yaml                   # Task descriptions & expected outputs
│
├── src/
│   ├── crew/
│   │   └── research_crew.py         # Crew assembly + score extraction
│   ├── agents/                      # Agent factory functions (one per agent)
│   ├── tasks/
│   │   └── research_tasks.py        # Task factory functions
│   ├── tools/
│   │   ├── search_tools.py          # ArXiv + Semantic Scholar tools
│   │   ├── citation_tools.py        # Citation formatter tool
│   │   └── doi_validator.py         # Live DOI verification via doi.org ✨
│   └── models/
│       └── critique_models.py       # IntegrityReport Pydantic model ✨
│
├── examples/
│   └── outputs/                     # Real sample reports (unedited)
│       ├── solid_state_batteries.md
│       └── self_organizing_maps.md
│
├── outputs/                         # Your generated reports saved here
└── tests/
    └── test_research_crew.py        # Unit tests (pytest + mocks)
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/raymondeakiki/researcher_framework.git
cd ai-researcher-framework

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

---

## Usage

### Web UI (recommended)

```bash
streamlit run app.py
```

Open http://localhost:8501, enter your API key and research topic, click **Run Research**.

### CLI

```bash
# Basic research query
python main.py "Research the current state of solid-state batteries"

# Use a faster/cheaper model
python main.py "CRISPR gene editing advances" --model gpt-4o-mini

# Specify output directory
python main.py "Federated learning in healthcare" --output ./reports

# Silent mode
python main.py "Quantum error correction" --no-verbose
```

### Python API

```python
from src.crew.research_crew import ResearchCrew

crew = ResearchCrew(topic="Transformer architectures in drug discovery", model="gpt-4o")
report, integrity = crew.run()

print(f"Score: {integrity.score}/100 ({integrity.score_label()})")
print(f"Verdict: {integrity.verdict.value}")
print(f"Flagged issues: {len(integrity.flagged_issues)}")
```

---

## Running Tests

```bash
pytest tests/ -v --cov=src
```

Tests use mocks — no real API key required.

---

## Design Decisions

- **Structured integrity scoring** — `IntegrityReport` is a Pydantic model, not free text. The score is always a real `int` you can log, display, and compare across runs.
- **Live DOI verification** — hallucinated citations are caught before the report is finalized, not just formatted.
- **Sequential pipeline with context passing** — each agent receives all prior outputs as context for deep coherence.
- **YAML-driven configuration** — agent personalities and task prompts are fully customizable without touching Python.
- **Free-tier first** — ArXiv and Semantic Scholar require no API keys. Works out of the box with just an OpenAI key.
- **Progress callbacks** — `ResearchCrew` accepts a `progress_callback(stage, message)` function, used by the Streamlit UI for live updates without polling.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built by [Raymonde Akiki](https://linkedin.com/in/raymonde-akiki) — AI Engineer & PhD Candidate*
