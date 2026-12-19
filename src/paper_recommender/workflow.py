"""The outer two-node LangGraph workflow.

ResearchAgent retrieves and scores candidates before WriterAgent renders the digest.
"""

from __future__ import annotations

from typing import Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from .models import Profile, RatedPaper, Recommendation, ResearchResult


class PipelineState(TypedDict, total=False):
    topic: str
    max_papers: int
    profile: dict[str, Any]
    feedback: list[dict[str, Any]]
    evaluations: list[dict[str, Any]]
    searches: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    report: str


class Researcher(Protocol):
    def run(self, topic: str, profile: Profile, feedback: list[RatedPaper], max_papers: int) -> ResearchResult: ...


class Writer(Protocol):
    def run(self, topic: str, profile: Profile, recommendations: list[Recommendation]) -> str: ...


def build_workflow(researcher: Researcher, writer: Writer):
    """Dependency injection keeps the workflow testable with fake agents."""

    def research_node(state: PipelineState) -> dict[str, Any]:
        result = researcher.run(
            topic=state["topic"],
            profile=Profile.model_validate(state["profile"]),
            feedback=[RatedPaper.model_validate(x) for x in state.get("feedback", [])],
            max_papers=state["max_papers"],
        )
        return result.model_dump(mode="json")

    def writer_node(state: PipelineState) -> dict[str, str]:
        if not state["recommendations"]:
            return {"report": ""}
        return {
            "report": writer.run(
                topic=state["topic"],
                profile=Profile.model_validate(state["profile"]),
                recommendations=[
                    Recommendation.model_validate(x) for x in state["recommendations"]
                ],
            )
        }

    graph = StateGraph(PipelineState)
    graph.add_node("research_agent", research_node)
    graph.add_node("writer_agent", writer_node)
    graph.add_edge(START, "research_agent")
    graph.add_edge("research_agent", "writer_agent")
    graph.add_edge("writer_agent", END)
    return graph.compile()
