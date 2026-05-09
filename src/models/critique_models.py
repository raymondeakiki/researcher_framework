"""
critique_models.py — Structured output models for the Critique Agent

These Pydantic models define the schema for the integrity report produced by
the Critique Agent. Using structured models (instead of free-text LLM output)
ensures the integrity score is always a real integer that can be displayed in
the UI, logged, and compared across runs.
"""

from enum import Enum
from typing import List, Literal

from pydantic import BaseModel, Field, field_validator


class CritiqueVerdict(str, Enum):
    APPROVED = "APPROVED"
    NEEDS_MINOR_REVISION = "NEEDS_MINOR_REVISION"
    NEEDS_MAJOR_REVISION = "NEEDS_MAJOR_REVISION"


class ConfidenceLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class IssueSeverity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class VerifiedClaim(BaseModel):
    claim: str = Field(..., description="The claim being verified")
    source: str = Field(..., description="Supporting source (Author, Year)")
    confidence: ConfidenceLevel = Field(default=ConfidenceLevel.HIGH)


class FlaggedIssue(BaseModel):
    issue: str = Field(..., description="Description of the problem")
    severity: IssueSeverity = Field(..., description="How serious is this issue")
    fix: str = Field(..., description="Suggested correction or caveat")


class IntegrityReport(BaseModel):
    """
    Structured integrity report produced by the Critique Agent.

    The `score` field is the key output — a 0–100 integer that is extracted
    reliably from the LLM response and surfaced in the UI and logs.
    """

    score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Overall integrity score from 0 (unreliable) to 100 (excellent)",
    )
    verdict: CritiqueVerdict = Field(
        ..., description="Overall editorial verdict on the analysis"
    )
    verified_claims: List[VerifiedClaim] = Field(
        default_factory=list,
        description="Claims confirmed to be well-supported by cited sources",
    )
    medium_confidence_claims: List[str] = Field(
        default_factory=list,
        description="Claims that are plausible but only partially supported",
    )
    flagged_issues: List[FlaggedIssue] = Field(
        default_factory=list,
        description="Hallucinations, logical leaps, or unsupported generalizations",
    )
    recommendation: str = Field(
        ...,
        description="Final recommendation for the synthesis agent",
    )

    @field_validator("score")
    @classmethod
    def score_must_be_valid(cls, v: int) -> int:
        if not 0 <= v <= 100:
            raise ValueError(f"Score must be between 0 and 100, got {v}")
        return v

    def score_label(self) -> str:
        """Human-readable label for the score range."""
        if self.score >= 85:
            return "Excellent"
        elif self.score >= 70:
            return "Good"
        elif self.score >= 50:
            return "Acceptable"
        else:
            return "Poor"

    def score_color(self) -> str:
        """Terminal color for Rich display."""
        if self.score >= 85:
            return "green"
        elif self.score >= 70:
            return "yellow"
        elif self.score >= 50:
            return "orange3"
        else:
            return "red"

    def to_markdown(self) -> str:
        """Render the integrity report as a Markdown section."""
        lines = [
            "## Integrity Report\n",
            f"- **Overall Score:** {self.score}/100 ({self.score_label()})",
            f"- **Verdict:** {self.verdict.value}\n",
        ]

        if self.verified_claims:
            lines.append("### Verified Claims (High Confidence)")
            for vc in self.verified_claims:
                lines.append(f"- {vc.claim} — *{vc.source}*")
            lines.append("")

        if self.medium_confidence_claims:
            lines.append("### Medium-Confidence Claims")
            for mc in self.medium_confidence_claims:
                lines.append(f"- {mc}")
            lines.append("")

        if self.flagged_issues:
            lines.append("### Flagged Issues")
            for fi in self.flagged_issues:
                lines.append(
                    f"- **Issue:** {fi.issue} | **Severity:** {fi.severity.value} | **Fix:** {fi.fix}"
                )
            lines.append("")

        lines.append(f"### Recommendation\n{self.recommendation}")
        return "\n".join(lines)


# Convenience alias used by the crew
CritiqueScore = IntegrityReport
