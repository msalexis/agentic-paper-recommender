from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from paper_recommender import arxiv_source, biorxiv_source, cli, x_source
from paper_recommender.models import Paper
from paper_recommender.store import LocalStore

NOW = datetime(2026, 12, 18, 17, 15, 30, tzinfo=timezone.utc)


def test_arxiv_submission_range_and_exact_boundary(monkeypatch):
    source = arxiv_source.ArxivSource(days=30)
    monkeypatch.setattr(arxiv_source, "datetime", Mock(now=lambda tz: NOW))
    cutoff = NOW - timedelta(days=30)

    def results(search):
        assert search.query == '(cat:cs.AI OR cat:cs.LG) AND submittedDate:[202611181715 TO 202612181715]'
        for when in (cutoff, cutoff - timedelta(seconds=1), NOW + timedelta(seconds=1)):
            yield SimpleNamespace(entry_id="2601.01234", title="Test", authors=[], published=when,
                                  summary="Summary", categories=[])

    monkeypatch.setattr(source.client, "results", results)
    paper, = source.search("cat:cs.AI OR cat:cs.LG")
    assert paper.published == "2026-11-18"


@pytest.mark.parametrize("days", [1, 7, 30])
def test_biorxiv_inclusive_dates(monkeypatch, days):
    source = biorxiv_source.BioRxivSource(days=days)
    monkeypatch.setattr(biorxiv_source, "date", Mock(wraps=date, today=lambda: NOW.date()))
    start = NOW.date() - timedelta(days=days - 1)
    dates = {start, NOW.date(), start - timedelta(days=1), NOW.date() + timedelta(days=1)}
    rows = [dict(date=str(d), doi=f"10.1101/{d}", title="Genomics", abstract="Text") for d in dates]
    fetch = Mock(return_value=rows)
    monkeypatch.setattr(source, "_fetch", fetch)
    papers = source.search("genomics")
    fetch.assert_called_once_with(f"{start}/{NOW.date()}/0/json")
    assert {date.fromisoformat(p.published) for p in papers} == {start, NOW.date()}


@pytest.mark.parametrize("days", [1, 7])
def test_x_post_window_on_retry_not_paper_age(monkeypatch, days):
    monkeypatch.setattr(x_source, "datetime", Mock(now=lambda tz: NOW))
    source = x_source.XSource("test", days=days)
    cutoff = NOW - timedelta(days=days)
    posts = [
        dict(id=str(i), created_at=when.isoformat(),
             entities={"urls": [{"expanded_url": f"https://arxiv.org/abs/1601.0000{i}"}]})
        for i, when in enumerate([cutoff, cutoff - timedelta(seconds=1), NOW + timedelta(seconds=1)])
    ]
    request = Mock(side_effect=[
        SimpleNamespace(status_code=200, json=lambda: {"meta": {"result_count": 0}}),
        SimpleNamespace(status_code=200, json=lambda: {"data": posts}),
    ])
    monkeypatch.setattr(x_source.requests, "get", request)
    lookup = Mock(return_value=Paper(paper_id="1601.00000", published="2016-01-01", title="Study",
                                     authors=[], abstract="Summary", url="https://arxiv.org/abs/1601.00000"))
    monkeypatch.setattr(source.arxiv, "get_by_id", lookup)
    paper, = source.search("drug discovery")
    assert paper.published == "2016-01-01"
    lookup.assert_called_once_with("1601.00000")
    assert request.call_count == 2
    for call in request.call_args_list:
        params = call.kwargs["params"]
        if days == 7:
            assert "start_time" not in params
        else:
            assert params["start_time"] == "2026-12-17T17:15:30Z"


@pytest.mark.parametrize("args", [
    ["--days", "0"], ["--days", "-2"], ["--count", "13"],
    ["--source", "arxiv", "--source", "x", "--days", "8"],
])
def test_invalid_options_fail_before_network(tmp_path, args):
    assert cli.main(["--data-dir", str(tmp_path), "recommend", *args]) == 2


def test_topic_and_ten_papers_end_to_end(monkeypatch, tmp_path, offline_agents):
    monkeypatch.setenv("X_BEARER_TOKEN", "offline")
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    terms = "drug discovery OR target discovery"

    def search(self, query, limit):
        assert self.days == 3 and self.max_queries == 1
        assert query == terms and limit == 12
        return [Paper(source="x", paper_id=f"arxiv:1601.{n:05}", published="2016-01-01",
                      title=f"Paper {n}", authors=[], abstract="Text", url="https://example.org")
                for n in range(limit)]

    monkeypatch.setattr(x_source.XSource, "search", search)
    assert cli.main(["--data-dir", str(tmp_path), "recommend", "--source", "x",
                     "--topic", terms, "--count", "10", "--days", "3"]) == 0
    run, = LocalStore(tmp_path).runs()
    assert len(run.papers) == 10 and len(run.evaluations) == 12
    assert run.days == 3 and run.max_papers == 10
    assert all(call["topic"] == terms for call in offline_agents)
    assert sum(len(c["candidates"]) for c in offline_agents[:-1]) == 12
    assert run.profile.model_dump() == offline_agents[-1]["profile"]
    assert [e.rank for e in run.evaluations if e.selected] == list(range(1, 11))
    assert run.evaluations[-1].decision == "Outside the top 10"
