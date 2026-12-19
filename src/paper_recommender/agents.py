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

from .models import Paper, Profile, RatedPaper, Recommendation, ReportDraft, ResearchSelection
from .sources import PaperSource


class NoRecommendationsError(RuntimeError):
    """The model selected no papers supported by retrieved records."""


class ResearchAgent:
    def __init__(
        self, model: ChatOpenAI, source: PaperSource | Sequence[PaperSource],
        trace: bool = False, *, fixed_queries: dict[str, str] | None = None,
    ) -> None:
        self.model = model
        providers = list(source) if isinstance(source, Sequence) else [source]
        self.sources = {provider.name: provider for provider in providers}
        if not providers or len(self.sources) != len(providers):
            raise ValueError("Provide at least one source with distinct source names")
        self.trace = trace
        self.fixed_queries = fixed_queries or {}
        if self.fixed_queries.keys() - self.sources.keys():
            raise ValueError("Fixed queries require an enabled source")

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
        searched: set[str] = set()
        interactive = [name for name in self.sources if name not in self.fixed_queries]
        hints = "\n".join(f"{name}: {self.sources[name].query_hint}" for name in interactive)

        def search(source: str, query: str, limit: int) -> dict | str:
            provider = self.sources[source]
            searched.add(source)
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
            return {
                "source": source,
                "query": query,
                "remaining_requests": getattr(provider, "remaining_requests", None),
                "results": [
                    {
                        "paper_id": paper.key,
                        "title": paper.title,
                        "published": paper.published,
                        "journal": paper.journal,
                        "authors": paper.authors[:4],
                        "categories": paper.categories,
                        "abstract_excerpt": paper.abstract[:650],
                        "social": paper.social.model_dump(mode="json", exclude_none=True) if paper.social else None,
                    }
                    for paper in papers
                ],
            }

        @tool
        def search_papers(source: str, query: str, limit: int = 8) -> str:
            """Search one configured source by name. Limit 1-12."""
            if self.trace:
                print(f"[Research Agent] search_papers({source!r}, {query!r}, limit={limit})", flush=True)
            source = source.strip().casefold()
            if source not in interactive:
                return f"Unknown source. Available sources: {', '.join(interactive)}"
            if getattr(self.sources[source], "remaining_requests", None) == 0:
                if self.trace:
                    print(f"[{source}] Request limit reached. No API call made.")
                return "No requests remaining. Rank the candidates already returned."
            result = search(source, query, limit)
            return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

        @tool
        def inspect_paper(paper_id: str) -> str:
            """Read the complete abstract and metadata of a paper returned by search_papers."""
            if self.trace:
                print(f"[Research Agent] inspect_paper({paper_id!r})", flush=True)
            paper = catalog.get(paper_id)
            if paper is None:
                return "Unknown paper ID. Call search_papers first and use an exact returned ID."
            return json.dumps({**paper.model_dump(mode="json"), "paper_id": paper.key})

        initial_results = {}
        for name, query in self.fixed_queries.items():
            if self.trace:
                print(f"[Pinned query] {name}: {query!r}", flush=True)
            initial_results[name] = search(name, query, 8)
        if not interactive and not catalog:
            raise NoRecommendationsError("No verified papers from the pinned query. Check search results above.")

        instructions = (
            f"Call search_papers for each of these sources only: {', '.join(interactive)}.\n{hints}\n"
            "Use 1-3 queries per source within its limit. Never call a source with zero remaining_requests. "
            "Start with the requested topic. Follow the source's retry instructions. "
            if interactive else "All searches are complete. Rank only the supplied results. "
        )
        agent = create_agent(
            model=self.model,
            tools=[search_papers, inspect_paper] if interactive else [inspect_paper],
            response_format=ToolStrategy(ResearchSelection),
            system_prompt=(
                "You are the RESEARCH AGENT in a two-agent paper recommender. "
                f"{instructions}"
                "Include any supplied pinned search results as verified candidates. "
                "Use the profile to rank papers, not as a list of required search terms. "
                "Inspect the most promising abstracts using inspect_paper. "
                "Select at most the requested number of distinct papers; fewer is fine. "
                "Only recommend IDs from supplied results or tools. Prioritize direct matches to the "
                "requested topic over general profile interests or speculative applications. "
                "If the same work appears twice, prefer the record with verified social data. "
                "Prefer substantive "
                "technical contributions and a little diversity. Use past feedback "
                "as soft evidence, not hard exclusion rules. Don't claim to have "
                "read full text or to know citation counts. Return an empty selection if no "
                "relevant verified papers remain after searching. Never retry an exhausted budget. "
                "When supplied, social metrics describe one post linking to a paper. "
                "Use engagement only to break ties on relevance and technical merit. "
                "Never penalize missing metrics or infer overall popularity or quality from them. "
                "Avoid ungrounded novelty/impact claims and be clear about uncertainty. "
                "Return a structured ranking and specific reasons."
            ),
        )
        prompt = {
            "topic": topic,
            "pinned_results": initial_results,
            "max_papers": max_papers,
            "profile": profile.model_dump(),
            "recent_feedback": [item.model_dump() for item in feedback[-15:]],
            "instruction": "Find actual papers in the configured sources and choose a few compelling ones for this reader.",
        }
        output = agent.invoke(
            {"messages": [{"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}]},
            config={"recursion_limit": 24},
        )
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
        if self.trace:
            for key, paper in catalog.items():
                status = "selected" if key in seen else "not selected"
                print(f"[Ranking] {key} | {status} | {paper.title}")
        for name in self.sources:
            if name not in searched:
                print(f"Research Agent did not search {name}.")
            elif self.trace:
                found = sum(p.source == name for p in catalog.values())
                chosen = sum(rec.paper.source == name for rec in verified)
                print(f"[{name}] Distinct verified papers: {found} | Selected: {chosen}")
        if not verified:
            if not searched:
                raise NoRecommendationsError("The Research Agent did not call any enabled source.")
            if not catalog:
                raise NoRecommendationsError("No verified papers reached the ranking step. Check search results above.")
            if not decision.choices:
                raise NoRecommendationsError(
                    f"The Research Agent reviewed {len(catalog)} verified candidates and selected none. "
                    f"Research overview: {decision.research_overview}"
                )
            raise NoRecommendationsError(
                f"None of the selected IDs matched the {len(catalog)} verified candidates."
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
                "For each paper with social metadata say explicitly 'Discovered on X' and "
                "name the journal when supplied or the preprint host separately. Do not claim the search was exhaustive. "
                "Social metrics describe a single post at retrieval time. Leave counts and "
                "post links to the verified appendix. Do not invent papers or paper IDs."
            ),
        )
        handoff = {
            "topic": topic,
            "research_overview": overview,
            "verified_recommendations": [rec.model_dump(mode="json") for rec in recommendations],
        }
        result = agent.invoke(
            {"messages": [{"role": "user", "content": json.dumps(handoff, ensure_ascii=False)}]},
            config={"recursion_limit": 10},
        )
        draft = ReportDraft.model_validate(result["structured_response"])
        # The references are programmatically guaranteed from verified results,
        # regardless of what text the writing LLM chooses to produce.
        links = []
        for rec in recommendations:
            paper = rec.paper
            links.append(f"- [{paper.title}]({paper.url}) — `{paper.key}`")
            if paper.journal:
                links.append(f"  - Published in {paper.journal}")
            if social := paper.social:
                counts = [
                    f"{value:,} {name}"
                    for name in ("likes", "reposts", "replies", "quotes", "impressions")
                    if (value := getattr(social, name)) is not None
                ]
                summary = ", ".join(counts) or "metrics unavailable"
                links.append(
                    f"  - Discovered on X via [this post]({social.post_url}) — {summary} "
                    f"(observed {social.retrieved_at:%Y-%m-%d %H:%M %Z})"
                )
        return draft.markdown.rstrip() + "\n\n---\n\n## Verified paper links\n\n" + "\n".join(links) + "\n"
