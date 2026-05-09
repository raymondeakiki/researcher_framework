"""
citation_tools.py — Citation Formatting Tool for the AI Researcher Framework

Provides formatting guidelines and structured instructions for the Citation Agent
to produce properly formatted APA 7th edition (default), IEEE, or MLA references.
"""

from typing import Type

from pydantic import BaseModel, Field

try:
    from crewai.tools import BaseTool
except ImportError:
    from crewai import BaseTool  # fallback for older versions


class CitationInput(BaseModel):
    """Input schema for the citation formatter tool."""

    raw_references: str = Field(
        ...,
        description=(
            "Raw or unformatted reference information to be formatted. "
            "Can be a block of bibliography entries, a list of paper metadata, "
            "or partially formatted references."
        ),
    )
    style: str = Field(
        default="APA",
        description="Citation style to apply: 'APA' (default), 'IEEE', or 'MLA'",
    )


class CitationFormatterTool(BaseTool):
    """
    Provides formatting guidelines and structured instructions to correctly
    format academic citations in APA 7th edition, IEEE, or MLA style.

    This tool returns style-specific templates and formatting rules that guide
    the Citation Agent in producing a polished, accurate reference list.
    """

    name: str = "Academic Citation Formatter"
    description: str = (
        "Format raw reference data into properly styled academic citations. "
        "Supports APA 7th edition (default), IEEE, and MLA 9th edition. "
        "Returns formatting templates and guidelines alongside the references."
    )
    args_schema: Type[BaseModel] = CitationInput

    # ── Style Templates ────────────────────────────────────────────────────────

    _STYLE_TEMPLATES: dict = {
        "APA": {
            "name": "APA 7th Edition",
            "journal": "Author, A. A., & Author, B. B. (Year). Title of article. *Journal Name*, *Volume*(Issue), page–page. https://doi.org/...",
            "book": "Author, A. A. (Year). *Title of work: Subtitle*. Publisher. https://doi.org/...",
            "chapter": "Author, A. A. (Year). Title of chapter. In E. Editor (Ed.), *Book title* (pp. page–page). Publisher.",
            "preprint": "Author, A. A. (Year). *Title of preprint*. arXiv. https://arxiv.org/abs/XXXXXX",
            "website": "Author, A. A. (Year, Month Day). *Title of webpage*. Site Name. URL",
            "notes": [
                "List up to 20 authors; use '...' then final author for 21+.",
                "Invert all author names: Last, F. M.",
                "Italicize journal names and book titles.",
                "Include DOI as a hyperlink when available.",
                "For no DOI, include the URL of the journal homepage.",
            ],
        },
        "IEEE": {
            "name": "IEEE",
            "journal": '[N] A. A. Author, B. B. Author, and C. C. Author, "Title of paper," *Journal Name*, vol. X, no. Y, pp. ZZZ–ZZZ, Mon. Year, doi: 10.XXXX/XXXXXX.',
            "conference": '[N] A. A. Author, "Title of paper," in *Proc. Conf. Name*, City, Country, Year, pp. ZZZ–ZZZ.',
            "book": "[N] A. A. Author, *Title of Book*, Nth ed. City, Country: Publisher, Year.",
            "notes": [
                "List up to 6 authors; use 'et al.' for 7+.",
                "Use abbreviated month names (Jan., Feb., etc.).",
                "Italicize journal and conference proceedings names.",
                "Number references sequentially in order of citation.",
            ],
        },
        "MLA": {
            "name": "MLA 9th Edition",
            "journal": 'Author Last, First, and Second Author Last, First. "Title of Article." *Journal Name*, vol. X, no. Y, Season Year, pp. ZZZ–ZZZ. DOI or URL.',
            "book": "Author Last, First. *Title of Book*. Publisher, Year.",
            "website": 'Author Last, First. "Page Title." *Website Name*, Day Month Year, URL. Accessed Day Month Year.',
            "notes": [
                "Only invert the first author's name.",
                "Italicize titles of larger works (journals, books).",
                "Quote titles of smaller works (articles, chapters).",
                "Include access date for online sources.",
            ],
        },
    }

    def _run(self, raw_references: str, style: str = "APA") -> str:
        style = style.upper().strip()

        if style not in self._STYLE_TEMPLATES:
            supported = ", ".join(self._STYLE_TEMPLATES.keys())
            return (
                f"Unsupported citation style '{style}'. "
                f"Supported styles: {supported}."
            )

        template = self._STYLE_TEMPLATES[style]
        style_name = template["name"]

        # Build formatting guide
        guide_lines = [
            f"## Citation Formatting Guide — {style_name}\n",
            "### Format Templates\n",
        ]

        for ref_type, fmt in template.items():
            if ref_type in ("name", "notes"):
                continue
            guide_lines.append(f"**{ref_type.title()}:**  \n`{fmt}`\n")

        guide_lines.append("### Key Rules\n")
        for note in template.get("notes", []):
            guide_lines.append(f"- {note}")

        guide_lines.append("\n---\n")
        guide_lines.append("## References to Format\n")
        guide_lines.append(raw_references)
        guide_lines.append("\n---\n")
        guide_lines.append("## Formatting Checklist\n")
        guide_lines.append(
            "- [ ] All author names correctly formatted\n"
            "- [ ] Publication years in parentheses\n"
            "- [ ] Journal/book titles italicized\n"
            "- [ ] DOI links formatted as https://doi.org/...\n"
            "- [ ] All in-text citations [N] matched to a References entry\n"
            "- [ ] References sorted by citation order (IEEE) or alphabetically (APA/MLA)\n"
        )

        return "\n".join(guide_lines)
