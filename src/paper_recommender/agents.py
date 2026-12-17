"""Two deliberately separate LangChain agents.

Researcher: autonomous tool-using agent searching arXiv and choosing papers.
Writer: synthesizes a report using only verified researcher handoff data.
"""

from __future__ import annotations

import json

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from .arxiv_source import ArxivSource, canonical_id
from .models import Profile, RatedPaper, Recommendation, ReportDraft, ResearchSelection


class ResearchAgent:
    def __init__(self, model: ChatOpenAI, source: ArxivSource, trace: bool = False) -> None:
        self.model = model
        self.source = source
        self.trace = trace

    def run(
        self,
        topic: str,
        profile: Profile,
        feedback: list[RatedPaper],
        max_papers: int,
    ) -> tuple[str, list[Recommendation]]:
        # The tool closure is intentionally scoped to ONE run. It is the trusted
        # registry of actual arXiv records. LLM-provided IDs are checked against it.
        catalog = {}

        @tool
        def search_arxiv(query: str, limit: int = 8) -> str:
            """Search real arXiv papers. Query examples: all:\"rough paths\", cat:cs.LG, ti:\"representation\". Limit 1-12."""
            papers = self.source.search(query, limit=limit)
            for paper in papers:
                catalog[paper.arxiv_id] = paper
            return json.dumps({
                "query": query,
                "results": [
                    {
                        "arxiv_id": paper.arxiv_id,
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
        def inspect_arxiv_paper(arxiv_id: str) -> str:
            """Read the complete abstract and metadata of a paper returned by search_arxiv."""
            paper = catalog.get(canonical_id(arxiv_id))
            if paper is None:
                return "Unknown arXiv ID. Call search_arxiv first and use an exact returned ID."
            return paper.model_dump_json()

        agent = create_agent(
            model=self.model,
            tools=[search_arxiv, inspect_arxiv_paper],
            response_format=ToolStrategy(ResearchSelection),
            system_prompt=(
                "You are the RESEARCH AGENT in a two-agent paper recommender. "
                "You MUST call search_arxiv before deciding anything. Search 1-3 "
                "well-chosen arXiv queries based on the topic and user profile, "
                "then inspect the most promising abstracts using inspect_arxiv_paper. "
                "Select at most the requested number of distinct papers; fewer is fine. "
                "Only recommend IDs you saw from the tools. Prefer substantive "
                "technical contributions and a little diversity. Use past feedback "
                "as soft evidence, not hard exclusion rules. Don't claim to have "
                "read full text, to know citation counts, or to know popularity: "
                "arXiv search supplies none of those in this prototype. "
                "Avoid ungrounded novelty/impact claims and be clear about uncertainty. "
                "Return a structured ranking and specific reasons."
            ),
        )
        prompt = {
            "topic": topic,
            "max_papers": max_papers,
            "profile": profile.model_dump(),
            "recent_feedback": [item.model_dump() for item in feedback[-15:]],
            "instruction": "Find actual papers on arXiv and choose a few compelling ones for this reader.",
        }
        output = agent.invoke(
            {"messages": [{"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}]},
            config={"recursion_limit": 24},
        )
        if self.trace:
            for message in output.get("messages", []):
                for call in getattr(message, "tool_calls", []):
                    if call.get("name") in {"search_arxiv", "inspect_arxiv_paper"}:
                        print(f"[Research Agent tool call] {call['name']} {call.get('args', {})}")
        decision = ResearchSelection.model_validate(output["structured_response"])
        verified: list[Recommendation] = []
        seen: set[str] = set()
        for choice in decision.choices:
            pid = canonical_id(choice.arxiv_id)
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
                "Research Agent didn't select any verified arXiv papers. "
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
                "title, arXiv URL, why it was selected, technical takeaway, and "
                "an uncertainty/limitation sentence where appropriate. "
                "Do not fabricate experimental results, theorems, citations, "
                "popularity, or full-paper conclusions: only abstracts were "
                "retrieved. Note briefly that these are abstract-based selections. "
                "Do not invent papers or arXiv IDs."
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
            f"- [{rec.paper.title}]({rec.paper.url}) — `{rec.paper.arxiv_id}`"
            for rec in recommendations
        )
        return draft.markdown.rstrip() + "\n\n---\n\n## Verified arXiv links\n\n" + links + "\n"
