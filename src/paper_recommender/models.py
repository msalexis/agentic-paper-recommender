"""Shared, validated data types passed between agents and persisted locally."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field


class PaperIdentity(BaseModel):
    source: str = Field(default="arxiv", pattern=r"^[a-z][a-z0-9_-]*$")
    paper_id: str = Field(min_length=1, validation_alias=AliasChoices("paper_id", "arxiv_id"))

    @property
    def key(self) -> str:
        """Keep historical arXiv references valid."""
        return self.paper_id if self.source == "arxiv" else f"{self.source}:{self.paper_id}"

    @property
    def arxiv_id(self) -> str | None:
        """Compatibility for callers reading older arXiv records."""
        return self.paper_id if self.source == "arxiv" else None


class Paper(PaperIdentity):
    title: str
    authors: list[str]
    abstract: str
    published: str
    url: str
    categories: list[str] = Field(default_factory=list)


class Choice(BaseModel):
    paper_id: str = Field(description="Exact paper_id including any source prefix from the search tool output")
    why_recommended: str = Field(description="Why this paper matches the user's interests")
    technical_interest: str = Field(description="Specific methodological or technical idea worth studying")


class ResearchSelection(BaseModel):
    research_overview: str = Field(description="Brief overview of the research themes observed")
    choices: list[Choice] = Field(description="Ranked papers, strongest recommendation first")


class ReportDraft(BaseModel):
    markdown: str = Field(description="A complete Markdown research digest, with paper citations")


class RatedPaper(PaperIdentity):
    title: str
    rating: Literal["up", "down"]
    reason: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now().astimezone().isoformat())


class Profile(BaseModel):
    topics: list[str] = Field(default_factory=lambda: [
        "statistical learning theory",
        "self-supervised representation learning",
        "agentic AI systems",
    ])
    what_i_value: list[str] = Field(default_factory=lambda: [
        "substantive theoretical ideas",
        "clear mathematical connections",
        "methods that might be useful for research",
    ])
    avoid: list[str] = Field(default_factory=lambda: [
        "minor variants without a clear new insight",
    ])


class Recommendation(BaseModel):
    paper: Paper
    why_recommended: str
    technical_interest: str


class StoredRun(BaseModel):
    run_id: str
    created_at: str
    topic: str
    papers: list[Recommendation]
    report_path: str
