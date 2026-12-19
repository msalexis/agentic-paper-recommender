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


class SocialMetadata(BaseModel):
    """Engagement on one observed post, measured at retrieval time."""
    platform: Literal["x"] = "x"
    post_id: str = Field(pattern=r"^[0-9]+$")
    post_url: str
    posted_at: datetime
    retrieved_at: datetime
    likes: int | None = Field(default=None, ge=0)
    reposts: int | None = Field(default=None, ge=0)
    replies: int | None = Field(default=None, ge=0)
    quotes: int | None = Field(default=None, ge=0)
    impressions: int | None = Field(default=None, ge=0)

    @property
    def interactions(self) -> int:
        return sum(value or 0 for value in (self.likes, self.reposts, self.replies, self.quotes))


class Paper(PaperIdentity):
    title: str
    authors: list[str]
    abstract: str
    published: str
    url: str
    categories: list[str] = Field(default_factory=list)
    journal: str | None = None
    social: SocialMetadata | None = None


class SearchQuery(BaseModel):
    query: str = Field(min_length=1, description="One concise search expression for this provider")


class SearchRecord(BaseModel):
    source: str
    query: str
    limit: int
    paper_ids: list[str] = Field(default_factory=list)
    error: str | None = None


class CandidateEvaluation(BaseModel):
    candidate_id: int = Field(ge=1)
    topic_relevance: int = Field(ge=1, le=10)
    profile_alignment: int = Field(ge=1, le=10)
    technical_interest: int = Field(ge=1, le=10)
    novelty_potential: int = Field(ge=1, le=10)
    rationale: str = Field(min_length=1, description="Concrete evidence for or against the match")
    takeaway: str = Field(min_length=1, description="Technical contribution supported by the abstract")


class EvaluationBatch(BaseModel):
    evaluations: list[CandidateEvaluation]


class RankedCandidate(CandidateEvaluation):
    paper_id: str
    title: str
    discovered_as: list[str]
    score: float
    rank: int
    selected: bool
    decision: str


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


class ResearchResult(BaseModel):
    recommendations: list[Recommendation]
    evaluations: list[RankedCandidate]
    searches: list[SearchRecord]


class StoredRun(BaseModel):
    run_id: str
    created_at: str
    topic: str
    papers: list[Recommendation]
    report_path: str
    profile: Profile | None = None
    max_papers: int | None = None
    days: int | None = None
    searches: list[SearchRecord] = Field(default_factory=list)
    evaluations: list[RankedCandidate] = Field(default_factory=list)
