"""Command-line interface: recommend, feedback, history, profile."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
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
    recommend.add_argument("--topic", default=None, help="Topic to investigate (defaults to first profile topic)")
    recommend.add_argument("--count", type=int, default=4, help="Maximum papers to recommend (1-8)")
    recommend.add_argument("--trace", action="store_true", help="Show tool calls, X requests and verification")
    recommend.add_argument("--x-query", help="Pin one X keyword expression for --source x (no automatic retry)")
    feedback = cmds.add_parser("feedback", help="Rate a paper in prior recommendations")
    feedback.add_argument("paper_id", help="Example: 2501.01234")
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

    fixed_queries = {}
    if args.x_query is not None:
        if "x" not in (args.source or []) or not args.x_query.strip():
            print("--x-query requires --source x and a nonempty expression")
            return 2
        fixed_queries["x"] = args.x_query

    sources = []
    for name in dict.fromkeys(args.source or ["arxiv"]):
        try:
            provider = SOURCE_TYPES[name]()
            if isinstance(provider, XSource):
                provider.trace = args.trace
                if args.x_query:
                    provider.max_queries = 1
            sources.append(provider)
        except ValueError as exc:
            print(f"Skipping {name}: {exc}")
            if name in fixed_queries:
                return 2
    if not sources:
        return 2

    if not os.environ.get("OPENAI_API_KEY") or os.environ["OPENAI_API_KEY"] == "your_api_key_here":
        print("Set OPENAI_API_KEY in .env (copy .env.example), then rerun.")
        return 2

    from langchain_openai import ChatOpenAI

    from .agents import NoRecommendationsError, ResearchAgent, WriterAgent
    from .workflow import build_workflow

    if not 1 <= args.count <= 8:
        print("--count must be an integer between 1 and 8")
        return 2

    profile = store.profile()
    topic = args.topic or (profile.topics[0] if profile.topics else None)
    if not topic:
        print("Specify --topic or add a topic to data/profile.json")
        return 2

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
    except NoRecommendationsError as exc:
        print(exc)
        return 1
    timestamp = datetime.now().astimezone().isoformat()
    run_id = uuid4().hex[:12]
    report_dir = store.data_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"digest_{run_id}.md"
    path.write_text(state["report"], encoding="utf-8")
    recommendations = [Recommendation.model_validate(x) for x in state["recommendations"]]
    store.save_run(StoredRun(
        run_id=run_id,
        created_at=timestamp,
        topic=topic,
        papers=recommendations,
        report_path=str(path),
    ))
    print(f"\nWrote report: {path}")
    print("\nRecommended papers:")
    for rec in recommendations:
        print(f"  {rec.paper.key} | {rec.paper.title}")
        if rec.paper.social:
            print(f"    Discovered on X: {rec.paper.social.post_url}")
    print("\nUse: paper-recs feedback PAPER_ID --rating up --reason 'why' ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
