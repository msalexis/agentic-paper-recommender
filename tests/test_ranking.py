from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from paper_recommender import agents, cli
from paper_recommender.arxiv_source import ArxivSource
from paper_recommender.models import (
    CandidateEvaluation, EvaluationBatch, Paper, Profile, SocialMetadata,
)
from paper_recommender.ranking import EvaluationError, rank_papers
from paper_recommender.store import LocalStore


def candidate(pid, *, via_x=False):
    paper = Paper(paper_id=pid, title=pid, authors=[], published="2026-12-16",
                  abstract="a" * 800 + " Full abstract.", url=f"https://arxiv.org/abs/{pid}")
    if via_x:
        paper.source = "x"
        paper.paper_id = f"arxiv:{pid}"
        now = datetime.now(timezone.utc)
        paper.social = SocialMetadata(post_id="123", post_url="https://x.com/i/status/123",
                                      posted_at=now, retrieved_at=now, likes=50)
    return paper


def score(index, topic=9, profile=8):
    return CandidateEvaluation(candidate_id=index, topic_relevance=topic, profile_alignment=profile,
                               technical_interest=7, novelty_potential=6, rationale="Fit", takeaway="Method")


def test_source_order_full_coverage_profile_weight_and_threshold():
    candidates = [candidate("a"), candidate("b", via_x=True), candidate("c"), candidate("b")]

    def evaluate(batch):
        assert [x["title"] for x in batch] == ["a", "b", "c"]
        assert all(x["abstract"].endswith("Full abstract.") for x in batch)
        assert all(set(x) == {"candidate_id", "title", "abstract"} for x in batch)
        return EvaluationBatch(evaluations=[score(3, 4, 10), score(1, 9, 3), score(2)])

    recommendations, rows = rank_papers(candidates, 3, evaluate)
    assert [p.paper.key for p in recommendations] == ["x:arxiv:b", "a"]
    assert rows[0].score == 8.05
    assert rows[0].discovered_as == ["b", "x:arxiv:b"]
    assert not rows[-1].selected and "minimum" in rows[-1].decision
    assert rank_papers(candidates[::-1], 3, evaluate) == (recommendations, rows)


@pytest.mark.parametrize("ids", [[1], [1, 1], [1, 3], [1, 2, 3]])
def test_incomplete_duplicate_or_invented_ids_never_rank(ids):
    evaluate = Mock(return_value=EvaluationBatch(evaluations=[score(i) for i in ids]))
    with pytest.raises(EvaluationError):
        rank_papers([candidate("a"), candidate("b")], 1, evaluate)
    assert evaluate.call_count == 2


def test_retry_only_incomplete_batch():
    evaluate = Mock(side_effect=[
        EvaluationBatch(evaluations=[score(i) for i in range(1, 9)]),
        EvaluationBatch(evaluations=[]), EvaluationBatch(evaluations=[score(9)]),
    ])
    selected, rows = rank_papers([candidate(str(i)) for i in range(9)], 9, evaluate)
    assert len(rows) == len(selected) == 9
    assert [len(call.args[0]) for call in evaluate.call_args_list] == [8, 1, 1]
    with pytest.raises(ValidationError):
        score(1, topic=11)


def test_arxiv_eleventh_result_reaches_evaluation_even_without_x(offline_agents, monkeypatch):
    source = ArxivSource()
    target = "2612.26987"

    def results(search):
        assert search.query == 'all:"representation learning"'
        assert search.max_results == 20
        for index in range(search.max_results):
            pid = target if index == 10 else f"2612.{29000-index}"
            yield SimpleNamespace(entry_id=f"https://arxiv.org/abs/{pid}v1", title=pid, authors=[],
                                  summary="Full text of abstract", categories=[],
                                  published=datetime(2026, 12, 16, tzinfo=timezone.utc))

    monkeypatch.setattr(source.client, "results", results)
    run = agents.ResearchAgent(None, source).run("representation learning", Profile(), [], 10)
    assert run.searches[0].paper_ids[10] == target
    assert len(run.evaluations) == 20
    assert any(e.paper_id == target for e in run.evaluations)
    assert any(c["title"] == target for call in offline_agents for c in call["candidates"])


def test_all_rejected_saved_without_writer(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setattr(ArxivSource, "search", lambda self, query, limit: [candidate("a")])
    invoke = Mock(return_value={"structured_response": EvaluationBatch(evaluations=[score(1, 2)])})
    monkeypatch.setattr(agents, "create_agent", lambda **kwargs: SimpleNamespace(invoke=invoke))
    assert cli.main(["--data-dir", str(tmp_path), "recommend"]) == 1
    run, = LocalStore(tmp_path).runs()
    assert not run.evaluations[0].selected
    assert not run.papers and not run.report_path
    invoke.assert_called_once()


@pytest.mark.parametrize("likes,first", [(None, "a"), (0, "b"), (80, "a")])
def test_engagement_only_breaks_ties_with_known_counts(likes, first):
    a, b = candidate("a", via_x=True), candidate("b", via_x=True)
    a.social.likes = likes
    evaluate = Mock(return_value=EvaluationBatch(evaluations=[score(2), score(1)]))
    selected, _ = rank_papers([b, a], 1, evaluate)
    assert selected[0].paper.title == first


def test_mixed_source_trace_and_saved_profile(tmp_path, monkeypatch, capsys, offline_agents):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("X_BEARER_TOKEN", "offline")
    store = LocalStore(tmp_path)
    profile = Profile(topics=["geometry"], what_i_value=["proofs"])
    store.profile_path.write_text(profile.model_dump_json())
    pid = "2612.26987"

    def results(self, search):
        yield SimpleNamespace(entry_id=pid, title=pid, authors=[], summary="An abstract",
                              categories=[], published=datetime.now(timezone.utc) - timedelta(days=1))

    monkeypatch.setattr("arxiv.Client.results", results)
    monkeypatch.setattr(cli.XSource, "search", lambda self, query, limit: [candidate(pid, via_x=True)])
    assert cli.main(["--data-dir", str(tmp_path), "recommend", "--source", "x", "--source", "arxiv",
                     "--days", "7", "--topic", "representation learning", "--count", "10", "--trace"]) == 0
    trace = capsys.readouterr().out
    assert str(store.profile_path) in trace
    assert '[arXiv request] (all:"representation learning") AND submittedDate:[' in trace
    for name in ("x", "arxiv"):
        assert f"[{name}] Distinct verified papers: 1 | Selected: 1" in trace
    run, = store.runs()
    assert run.profile == profile
    assert all(call["profile"] == profile.model_dump() for call in offline_agents)
    assert [s.limit for s in run.searches] == [12, 20]
    row, = run.evaluations
    assert row.discovered_as == [pid, f"x:arxiv:{pid}"]
    assert run.papers[0].paper.social.post_id == "123"
