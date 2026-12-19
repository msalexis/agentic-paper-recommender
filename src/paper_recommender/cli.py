"""Command-line interface: recommend, feedback, history, profile."""

from __future__ import annotations

import argparse
import os
import shlex
from datetime import date, datetime
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from .arxiv_source import ArxivSource
from .biorxiv_source import BioRxivSource
from .models import Recommendation, StoredRun
from .store import LocalStore
from .x_source import XSource


SOURCE_TYPES = {provider.name: provider for provider in (ArxivSource, BioRxivSource, XSource)}


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Two-agent paper research recommender")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Local memory and report directory")
    cmds = parser.add_subparsers(dest="command", required=True)
    recommend = cmds.add_parser("recommend", help="Search papers, reason over them, and write a digest")
    recommend.add_argument(
        "--source", action="append", choices=SOURCE_TYPES,
        help="Repeat to search multiple sources (default: arxiv)",
    )
    recommend.add_argument(
        "--topic", help="Ranking topic and, for X, a single search expression. Defaults to profile-guided search.",
    )
    recommend.add_argument(
        "--days", type=int, metavar="N",
        help="Look back N days for X posts (1-7), arXiv submissions or bioRxiv posting dates.",
    )
    recommend.add_argument("--count", type=int, default=4, help="Maximum papers to recommend (1-12)")
    recommend.add_argument("--trace", action="store_true", help="Show queries, verification, scores and ranking decisions")
    feedback = cmds.add_parser("feedback", help="Rate a paper in prior recommendations")
    feedback.add_argument("paper_id", help="Recommended paper ID, DOI or paper URL from the digest")
    feedback.add_argument("--rating", choices=["up", "down"], required=True)
    feedback.add_argument("--reason", default="", help="Why you liked or disliked the paper")
    cmds.add_parser("history", help="List previous recommendation runs")
    cmds.add_parser("profile", help="Show location and contents of editable preference profile")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path.cwd() / ".env")
    args = make_parser().parse_args(argv)
    store = LocalStore(args.data_dir)

    if args.command == "profile":
        print(f"Profile path: {store.profile_path}")
        print(store.profile_path.read_text(encoding="utf-8"))
        print("Edit this JSON file, then rerun recommendations. No database needed.")
        return 0

    if args.command == "history":
        runs = store.runs()
        if not runs:
            print("No runs yet. Try: paper-recs recommend --topic 'representation learning'")
        for run in reversed(runs):
            print(f"{run.created_at} | {run.topic} | {len(run.papers)} papers | {run.report_path}")
            for rec in run.papers:
                print(f"  {rec.paper.key}: {rec.paper.title}")
        return 0

    if args.command == "feedback":
        try:
            record = store.add_feedback(args.paper_id, args.rating, args.reason)
        except ValueError as exc:
            print(f"Feedback error: {exc}")
            return 2
        print(f"Saved {record.rating} rating for {record.key}: {record.title}")
        return 0

    names = list(dict.fromkeys(args.source or ["arxiv"]))
    if not 1 <= args.count <= 12:
        print("--count must be an integer between 1 and 12")
        return 2
    if args.days is not None:
        if not 1 <= args.days < date.today().toordinal():
            print("--days must be a positive number of days within the supported date range")
            return 2
        if "x" in names and args.days > 7:
            print("X recent search supports --days 1 through 7. Use academic sources alone for longer windows.")
            return 2

    profile = store.profile()
    if args.trace:
        print(f"[Profile] {store.profile_path}")
    topic = args.topic.strip() if args.topic is not None else next(iter(profile.topics), "").strip()
    if not topic:
        print("Specify a nonempty --topic or add a topic to your profile")
        return 2

    fixed_queries = {"x": topic} if "x" in names and args.topic is not None else {}
    sources = []
    for name in names:
        try:
            provider = SOURCE_TYPES[name](days=args.days) if args.days is not None else SOURCE_TYPES[name]()
            if isinstance(provider, (ArxivSource, XSource)):
                provider.trace = args.trace
            if isinstance(provider, XSource) and name in fixed_queries:
                provider.max_queries = 1
            sources.append(provider)
        except ValueError as exc:
            print(f"Skipping {name}: {exc}")
            fixed_queries.pop(name, None)
    if not sources:
        return 2

    if not os.environ.get("OPENAI_API_KEY") or os.environ["OPENAI_API_KEY"] == "your_api_key_here":
        print("Set OPENAI_API_KEY in .env (copy .env.example), then rerun.")
        return 2

    from langchain_openai import ChatOpenAI

    from .agents import NoRecommendationsError, ResearchAgent, WriterAgent
    from .ranking import EvaluationError
    from .workflow import build_workflow

    model_name = os.environ.get("MODEL_NAME", "gpt-4.1-mini")
    model = ChatOpenAI(model=model_name, timeout=90, max_retries=2)
    graph = build_workflow(
        ResearchAgent(model, sources, trace=args.trace, fixed_queries=fixed_queries),
        WriterAgent(model),
    )

    print(f"Running Research Agent -> Writer Agent for: {topic}", flush=True)
    try:
        state = graph.invoke({
            "topic": topic,
            "max_papers": args.count,
            "profile": profile.model_dump(),
            "feedback": [x.model_dump() for x in store.feedback()],
        })
    except (NoRecommendationsError, EvaluationError) as exc:
        print(exc)
        return 1
    created_at = datetime.now().astimezone()
    run_id = uuid4().hex[:12]
    path = store.save_report(state["report"], created_at) if state["report"] else None
    recommendations = [Recommendation.model_validate(x) for x in state["recommendations"]]
    store.save_run(StoredRun(
        run_id=run_id,
        created_at=created_at.isoformat(),
        topic=topic,
        papers=recommendations,
        report_path=str(path) if path else "",
        profile=profile, max_papers=args.count, days=args.days,
        evaluations=state["evaluations"], searches=state["searches"],
    ))
    if not recommendations:
        print(f"No papers met the topic threshold. Evaluations saved for run {run_id}.")
        return 1
    print(f"\nWrote report: {path}")
    print("\nRecommended papers:")
    for rec in recommendations:
        print(f"  {rec.paper.key} | {rec.paper.title}")
        if rec.paper.social:
            print(f"    Discovered on X: {rec.paper.social.post_url}")
    example = shlex.join([
        "paper-recs", "--data-dir", str(args.data_dir), "feedback",
        recommendations[0].paper.key, "--rating", "up", "--reason", "Why this paper was useful",
    ])
    print(f"\nExample feedback command\n  {example}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
