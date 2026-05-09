"""
search_tools.py — Academic Search Tools for the AI Researcher Framework

Provides two custom CrewAI tools:
  - ArxivSearchTool       : Searches ArXiv.org for preprints and papers
  - SemanticScholarTool   : Searches Semantic Scholar across all disciplines
"""

import logging
from typing import Optional, Type

import requests
from pydantic import BaseModel, Field

try:
    from crewai.tools import BaseTool
except ImportError:
    from crewai import BaseTool  # fallback for older versions

try:
    import arxiv

    _ARXIV_AVAILABLE = True
except ImportError:
    _ARXIV_AVAILABLE = False
    logging.warning(
        "The 'arxiv' package is not installed. "
        "Run `pip install arxiv` to enable ArXiv search."
    )

logger = logging.getLogger(__name__)


# ── Input Schemas ──────────────────────────────────────────────────────────────


class ArxivSearchInput(BaseModel):
    """Input schema for the ArXiv search tool."""

    query: str = Field(
        ...,
        description="Academic search query — e.g. 'solid-state battery electrolyte 2024'",
    )
    max_results: int = Field(
        default=5, description="Maximum number of papers to return (1–10)"
    )


class SemanticScholarInput(BaseModel):
    """Input schema for the Semantic Scholar search tool."""

    query: str = Field(
        ..., description="Academic search query across all research disciplines"
    )
    limit: int = Field(default=5, description="Number of results to return (1–10)")


# ── ArXiv Tool ─────────────────────────────────────────────────────────────────


class ArxivSearchTool(BaseTool):
    """
    Search ArXiv.org for academic preprints and papers.

    Best suited for: computer science, mathematics, physics,
    quantitative biology, economics, and electrical engineering.
    """

    name: str = "ArXiv Academic Search"
    description: str = (
        "Search ArXiv.org for academic preprints and research papers. "
        "Best for CS, ML, physics, mathematics, and quantitative biology. "
        "Returns titles, authors, abstracts, publication dates, and URLs."
    )
    args_schema: Type[BaseModel] = ArxivSearchInput

    def _run(self, query: str, max_results: int = 5) -> str:
        if not _ARXIV_AVAILABLE:
            return (
                "The 'arxiv' package is not installed. "
                "Install it with: pip install arxiv"
            )

        try:
            client = arxiv.Client()
            search = arxiv.Search(
                query=query,
                max_results=min(max_results, 10),
                sort_by=arxiv.SortCriterion.Relevance,
            )

            results = []
            for paper in client.results(search):
                author_names = [a.name for a in paper.authors]
                results.append(
                    {
                        "title": paper.title,
                        "authors": author_names,
                        "published": str(paper.published.date()),
                        "abstract": (
                            paper.summary[:600] + "..."
                            if len(paper.summary) > 600
                            else paper.summary
                        ),
                        "url": paper.entry_id,
                        "doi": paper.doi or "N/A",
                        "categories": paper.categories[:3],
                    }
                )

            if not results:
                return f"No papers found on ArXiv for query: '{query}'"

            lines = [f"## ArXiv Results — '{query}'\n"]
            for i, p in enumerate(results, 1):
                authors_display = ", ".join(p["authors"][:3])
                if len(p["authors"]) > 3:
                    authors_display += " et al."
                lines.append(
                    f"### {i}. {p['title']}\n"
                    f"**Authors:** {authors_display}  \n"
                    f"**Published:** {p['published']}  \n"
                    f"**Categories:** {', '.join(p['categories'])}  \n"
                    f"**URL:** {p['url']}  \n"
                    f"**DOI:** {p['doi']}  \n"
                    f"**Abstract:** {p['abstract']}\n"
                )

            return "\n".join(lines)

        except Exception as exc:
            logger.error("ArXiv search failed for query '%s': %s", query, exc)
            return f"ArXiv search encountered an error: {exc}"


# ── Semantic Scholar Tool ──────────────────────────────────────────────────────


class SemanticScholarTool(BaseTool):
    """
    Search Semantic Scholar for academic papers across all research disciplines.

    Uses the free public API — no API key required.
    Returns titles, authors, year, venue, citation count, abstract, and DOI.
    """

    name: str = "Semantic Scholar Search"
    description: str = (
        "Search Semantic Scholar for academic papers across all disciplines. "
        "Returns paper metadata including citation counts, abstracts, and DOI links. "
        "Free to use — no API key required."
    )
    args_schema: Type[BaseModel] = SemanticScholarInput

    _BASE_URL: str = "https://api.semanticscholar.org/graph/v1/paper/search"
    _FIELDS: str = (
        "title,authors,year,abstract,url,externalIds," "citationCount,publicationVenue"
    )

    def _run(self, query: str, limit: int = 5) -> str:
        try:
            response = requests.get(
                self._BASE_URL,
                params={
                    "query": query,
                    "limit": min(limit, 10),
                    "fields": self._FIELDS,
                },
                headers={"User-Agent": "AI-Researcher-Framework/1.0"},
                timeout=15,
            )
            response.raise_for_status()
            papers = response.json().get("data", [])

            if not papers:
                return f"No papers found on Semantic Scholar for query: '{query}'"

            lines = [f"## Semantic Scholar Results — '{query}'\n"]
            for i, paper in enumerate(papers, 1):
                authors = paper.get("authors", [])
                author_str = ", ".join(a.get("name", "") for a in authors[:3])
                if len(authors) > 3:
                    author_str += " et al."

                doi = (paper.get("externalIds") or {}).get("DOI")
                doi_link = f"https://doi.org/{doi}" if doi else "N/A"
                venue = (paper.get("publicationVenue") or {}).get("name", "N/A")
                abstract = paper.get("abstract") or "No abstract available."
                if len(abstract) > 600:
                    abstract = abstract[:600] + "..."

                lines.append(
                    f"### {i}. {paper.get('title', 'Untitled')}\n"
                    f"**Authors:** {author_str}  \n"
                    f"**Year:** {paper.get('year', 'N/A')}  \n"
                    f"**Venue:** {venue}  \n"
                    f"**Citations:** {paper.get('citationCount', 0)}  \n"
                    f"**DOI:** {doi_link}  \n"
                    f"**URL:** {paper.get('url', 'N/A')}  \n"
                    f"**Abstract:** {abstract}\n"
                )

            return "\n".join(lines)

        except requests.Timeout:
            return "Semantic Scholar search timed out. Please retry."
        except requests.HTTPError as exc:
            logger.error("Semantic Scholar HTTP error: %s", exc)
            return f"Semantic Scholar API error: {exc}"
        except Exception as exc:
            logger.error("Semantic Scholar search failed: %s", exc)
            return f"Semantic Scholar search encountered an error: {exc}"
