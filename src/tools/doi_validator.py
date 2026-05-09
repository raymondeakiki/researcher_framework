"""
doi_validator.py — Real DOI Verification Tool

Unlike the CitationFormatterTool (which only returns formatting templates),
this tool makes live HTTP requests to doi.org to verify that cited DOIs
actually resolve. Hallucinated DOIs will return a 404 and be flagged.
"""

import logging
import re
from typing import List, Type

import requests
from pydantic import BaseModel, Field

try:
    from crewai.tools import BaseTool
except ImportError:
    from crewai import BaseTool

logger = logging.getLogger(__name__)

DOI_PATTERN = re.compile(
    r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9a-z]+)\b", re.IGNORECASE
)


class DOIValidatorInput(BaseModel):
    """Input schema for the DOI validator tool."""

    text: str = Field(
        ...,
        description=(
            "A block of text (bibliography, report section, or citation list) "
            "from which DOIs will be extracted and verified against doi.org."
        ),
    )


class DOIValidatorTool(BaseTool):
    """
    Extract all DOIs from a text block and verify each one resolves via doi.org.

    This catches hallucinated citations before they reach the final report.
    A DOI that returns HTTP 404 is flagged as potentially fabricated.
    """

    name: str = "DOI Citation Validator"
    description: str = (
        "Extract all DOIs from a bibliography or report section and verify each "
        "one resolves via doi.org. Returns a structured report of valid, invalid, "
        "and unresolvable DOIs. Use this to catch hallucinated citations."
    )
    args_schema: Type[BaseModel] = DOIValidatorInput

    _RESOLVE_URL = "https://doi.org/"
    _TIMEOUT = 8  # seconds per DOI

    def _run(self, text: str) -> str:
        dois = self._extract_dois(text)

        if not dois:
            return (
                "No DOIs found in the provided text. "
                "Ensure references include DOI links in the format https://doi.org/10.XXXX/... "
                "or bare DOIs like 10.XXXX/..."
            )

        valid: List[str] = []
        invalid: List[str] = []
        unresolvable: List[str] = []

        for doi in dois:
            status = self._check_doi(doi)
            if status == "valid":
                valid.append(doi)
            elif status == "invalid":
                invalid.append(doi)
            else:
                unresolvable.append(doi)

        return self._format_report(dois, valid, invalid, unresolvable)

    def _extract_dois(self, text: str) -> List[str]:
        """Extract unique DOIs from text using regex."""
        matches = DOI_PATTERN.findall(text)
        # Deduplicate while preserving order
        seen = set()
        unique = []
        for doi in matches:
            doi_clean = doi.rstrip(".")
            if doi_clean not in seen:
                seen.add(doi_clean)
                unique.append(doi_clean)
        return unique

    def _check_doi(self, doi: str) -> str:
        """
        Verify a DOI by sending a HEAD request to doi.org.

        Returns:
            'valid'        — DOI resolves (2xx or 3xx redirect)
            'invalid'      — DOI returns 404 (likely hallucinated)
            'unresolvable' — Network error or timeout
        """
        url = f"{self._RESOLVE_URL}{doi}"
        try:
            response = requests.head(
                url,
                allow_redirects=True,
                timeout=self._TIMEOUT,
                headers={"User-Agent": "AI-Researcher-Framework/1.0 (DOI-Validator)"},
            )
            if response.status_code == 404:
                return "invalid"
            elif response.status_code < 400:
                return "valid"
            else:
                logger.warning("DOI %s returned status %d", doi, response.status_code)
                return "unresolvable"
        except requests.Timeout:
            logger.warning("DOI check timed out: %s", doi)
            return "unresolvable"
        except requests.RequestException as exc:
            logger.warning("DOI check failed for %s: %s", doi, exc)
            return "unresolvable"

    def _format_report(
        self,
        all_dois: List[str],
        valid: List[str],
        invalid: List[str],
        unresolvable: List[str],
    ) -> str:
        lines = [
            f"## DOI Validation Report\n",
            f"**Total DOIs found:** {len(all_dois)}  ",
            f"**✓ Valid:** {len(valid)}  ",
            f"**✗ Invalid (likely hallucinated):** {len(invalid)}  ",
            f"**? Unresolvable (network/timeout):** {len(unresolvable)}\n",
        ]

        if valid:
            lines.append("### ✓ Verified DOIs")
            for doi in valid:
                lines.append(f"- `{doi}` → https://doi.org/{doi}")
            lines.append("")

        if invalid:
            lines.append("### ✗ Invalid DOIs — POTENTIAL HALLUCINATIONS")
            lines.append(
                "> These DOIs returned HTTP 404. They may be fabricated by the LLM. "
                "Remove or replace them before publishing.\n"
            )
            for doi in invalid:
                lines.append(f"- `{doi}` — **NOT FOUND**")
            lines.append("")

        if unresolvable:
            lines.append("### ? Unresolvable DOIs (network issue or timeout)")
            lines.append(
                "> These could not be checked. Verify manually before publishing.\n"
            )
            for doi in unresolvable:
                lines.append(f"- `{doi}`")
            lines.append("")

        # Integrity verdict
        if not invalid:
            lines.append(
                "**Citation Integrity: PASS** — All verifiable DOIs resolved successfully."
            )
        else:
            pct = round(len(invalid) / len(all_dois) * 100)
            lines.append(
                f"**Citation Integrity: FAIL** — {pct}% of DOIs are invalid. "
                "Review and correct flagged references."
            )

        return "\n".join(lines)
