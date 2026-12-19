"""The outer two-node LangGraph workflow.

ResearchAgent's internal graph runs tool calls. Outer graph transfers verified
research data to WriterAgent and returns the rendered report.
"""

from __future__ import annotations

from typing import Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from .models import Profile, RatedPaper, Recommendation


class PipelineState(TypedDict, total=False):
    topic: str
    max_papers: int
    profile: dict[str, Any]
    feedback: list[dict[str, Any]]
    research_overview: str
    recommendations: list[dict[str, Any]]
    report: str


class Researcher(Protocol):
    def run(self, topic: str, profile: Profile, feedback: list[RatedPaper], max_papers: int) -> tuple[str, list[Recommendation]]: ...


class Writer(Protocol):
    def run(self, topic: str, overview: str, recommendations: list[Recommendation]) -> str: ...


def build_workflow(researcher: Researcher, writer: Writer):
    """Dependency injection keeps the workflow testable with fake agents."""

    def research_node(state: PipelineState) -> dict[str, Any]:
        overview, selected = researcher.run(
            topic=state["topic"],
            profile=Profile.model_validate(state["profile"]),
            feedback=[RatedPaper.model_validate(x) for x in state.get("feedback", [])],
            max_papers=state["max_papers"],
        )
        return {
            "research_overview": overview,
            "recommendations": [paper.model_dump(mode="json") for paper in selected],
        }

    def writer_node(state: PipelineState) -> dict[str, str]:
        return {
            "report": writer.run(
                topic=state["topic"],
                overview=state["research_overview"],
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
