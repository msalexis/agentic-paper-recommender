"""Two deliberately separate LangChain agents.

Researcher: autonomous tool-using agent searching configured sources and choosing papers.
Writer: synthesizes a report using only verified researcher handoff data.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from .sources import PaperSource
from .models import Paper, Profile, RatedPaper, Recommendation, ReportDraft, ResearchSelection


class ResearchAgent:
    def __init__(self, model: ChatOpenAI, source: PaperSource | Sequence[PaperSource], trace: bool = False) -> None:
        self.model = model
        providers = list(source) if isinstance(source, Sequence) else [source]
        self.sources = {provider.name: provider for provider in providers}
        if not providers or len(self.sources) != len(providers):
            raise ValueError("Provide at least one source with distinct source names")
        self.trace = trace

    def run(
        self,
        topic: str,
        profile: Profile,
        feedback: list[RatedPaper],
        max_papers: int,
    ) -> tuple[str, list[Recommendation]]:
        # The tool closure is intentionally scoped to ONE run. It is the trusted
        # registry of retrieved records. LLM-provided IDs are checked against it.
        catalog: dict[str, Paper] = {}
        hints = "\n".join(f"{name}: {provider.query_hint}" for name, provider in self.sources.items())

        @tool
        def search_papers(source: str, query: str, limit: int = 8) -> str:
            """Search one configured source by name. Limit 1-12."""
            provider = self.sources.get(source)
            if provider is None:
                return f"Unknown source. Available sources: {', '.join(self.sources)}"
            limit = max(1, min(limit, 12))
            try:
                papers = provider.search(query, limit=limit)[:limit]
            except OSError as exc:
                message = f"Search failed for {source}: {exc}"
                print(message)
                return message
            for paper in papers:
                if paper.source != source:
                    raise ValueError(f"{source} returned a paper from {paper.source}")
                catalog[paper.key] = paper
            return json.dumps({
                "query": query,
                "results": [
                    {
                        "paper_id": paper.key,
                        "title": paper.title,
                        "published": paper.published,
                        "authors": paper.authors[:4],
                        "categories": paper.categories,
                        "abstract_excerpt": paper.abstract[:650],
                    }
                    for paper in papers
                ],
            }, ensure_ascii=False)

        @tool
        def inspect_paper(paper_id: str) -> str:
            """Read the complete abstract and metadata of a paper returned by search_papers."""
            paper = catalog.get(paper_id)
            if paper is None:
                return "Unknown paper ID. Call search_papers first and use an exact returned ID."
            return json.dumps({**paper.model_dump(), "paper_id": paper.key})

        agent = create_agent(
            model=self.model,
            tools=[search_papers, inspect_paper],
            response_format=ToolStrategy(ResearchSelection),
            system_prompt=(
                "You are the RESEARCH AGENT in a two-agent paper recommender. "
                f"Available sources and query syntax:\n{hints}\n"
                "Call search_papers for each configured source. Use 1-3 "
                "queries per source based on the topic and user profile, "
                "then inspect the most promising abstracts using inspect_paper. "
                "Select at most the requested number of distinct papers; fewer is fine. "
                "Only recommend IDs you saw from the tools. Prefer substantive "
                "technical contributions and a little diversity. Use past feedback "
                "as soft evidence, not hard exclusion rules. Don't claim to have "
                "read full text, to know citation counts, or to know popularity: "
                "metadata search supplies none of those in this prototype. "
                "Avoid ungrounded novelty/impact claims and be clear about uncertainty. "
                "Return a structured ranking and specific reasons."
            ),
        )
        prompt = {
            "topic": topic,
            "max_papers": max_papers,
            "profile": profile.model_dump(),
            "recent_feedback": [item.model_dump() for item in feedback[-15:]],
            "instruction": "Find actual papers in the configured sources and choose a few compelling ones for this reader.",
        }
        output = agent.invoke(
            {"messages": [{"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}]},
            config={"recursion_limit": 24},
        )
        if self.trace:
            for message in output.get("messages", []):
                for call in getattr(message, "tool_calls", []):
                    if call.get("name") in {"search_papers", "inspect_paper"}:
                        print(f"[Research Agent tool call] {call['name']} {call.get('args', {})}")
        decision = ResearchSelection.model_validate(output["structured_response"])
        verified: list[Recommendation] = []
        seen: set[str] = set()
        for choice in decision.choices:
            pid = choice.paper_id
            if pid in catalog and pid not in seen:
                verified.append(Recommendation(
                    paper=catalog[pid],
                    why_recommended=choice.why_recommended,
                    technical_interest=choice.technical_interest,
                ))
                seen.add(pid)
            if len(verified) >= max_papers:
                break
        if not verified:
            raise RuntimeError(
                "Research Agent didn't select any verified papers. "
                "Try a more specific topic or rerun."
            )
        return decision.research_overview, verified


class WriterAgent:
    def __init__(self, model: ChatOpenAI) -> None:
        self.model = model

    def run(self, topic: str, overview: str, recommendations: list[Recommendation]) -> str:
        # Deliberately a different LangChain agent with a different job/prompt.
        # No tools: it cannot independently fetch or invent additional sources.
        agent = create_agent(
            model=self.model,
            tools=[],
            response_format=ToolStrategy(ReportDraft),
            system_prompt=(
                "You are the WRITER AGENT in a two-agent paper recommender. "
                "Produce a clean, useful Markdown research digest for a technical "
                "reader. Use ONLY the provided verified paper records and the "
                "Research Agent's notes. Write a concise overview, then a numbered "
                "recommendation section. Each paper entry must include its exact "
                "title, source URL, why it was selected, technical takeaway, and "
                "an uncertainty/limitation sentence where appropriate. "
                "Do not fabricate experimental results, theorems, citations, "
                "popularity, or full-paper conclusions: only abstracts were "
                "retrieved. Note briefly that these are abstract-based selections. "
                "Do not invent papers or paper IDs."
            ),
        )
        handoff = {
            "topic": topic,
            "research_overview": overview,
            "verified_recommendations": [rec.model_dump() for rec in recommendations],
        }
        result = agent.invoke(
            {"messages": [{"role": "user", "content": json.dumps(handoff, ensure_ascii=False)}]},
            config={"recursion_limit": 10},
        )
        draft = ReportDraft.model_validate(result["structured_response"])
        # The references are programmatically guaranteed from verified results,
        # regardless of what text the writing LLM chooses to produce.
        links = "\n".join(
            f"- [{rec.paper.title}]({rec.paper.url}) — `{rec.paper.key}`"
            for rec in recommendations
        )
        return draft.markdown.rstrip() + "\n\n---\n\n## Verified paper links\n\n" + links + "\n"
