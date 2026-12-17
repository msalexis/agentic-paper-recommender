import json
from datetime import date, timedelta
from io import BytesIO
from types import SimpleNamespace

import pytest

from paper_recommender import agents, biorxiv_source
from paper_recommender.models import Paper, Profile, StoredRun
from paper_recommender.store import LocalStore


def test_biorxiv_fetches_each_search_and_never_falls_back(monkeypatch):
    today = date.today()
    yesterday = today - timedelta(days=1)
    row = dict(doi="10.1101/123", title="A paper", abstract="Cell growth",
               date=str(today), authors="Lee A; Smith B", category="genetics")
    stale = dict(row, doi="10.1101/old", date=str(yesterday - timedelta(days=1)))
    updated = dict(row, doi="10.1101/456", date=str(yesterday))
    pages = iter([[stale, row, row], [updated], []])

    def fetch(request, timeout):
        assert request.full_url == f"https://api.biorxiv.org/details/biorxiv/{yesterday}/{today}/0/json"
        assert "no-cache" in request.get_header("Cache-control")
        rows = next(pages, None)
        if rows is None:
            raise TimeoutError("offline")
        return BytesIO(json.dumps({"messages": [{"status": "ok"}], "collection": rows}).encode())

    monkeypatch.setattr(biorxiv_source, "urlopen", fetch)
    source = biorxiv_source.BioRxivSource()
    paper, = source.search("CELL genetics")
    assert paper.key == "biorxiv:10.1101/123"
    assert paper.url == "https://doi.org/10.1101/123"
    assert paper.authors == ["Lee A", "Smith B"]
    assert source.search("CELL genetics")[0].paper_id == "10.1101/456"
    assert source.search("CELL genetics") == []
    with pytest.raises(TimeoutError, match="offline"):
        source.search("CELL genetics")


@pytest.mark.parametrize("body", [b"bad json", b'{"messages":[{"status":"error"}],"collection":[]}'])
def test_biorxiv_reports_invalid_responses(monkeypatch, body):
    monkeypatch.setattr(biorxiv_source, "urlopen", lambda request, timeout: BytesIO(body))
    with pytest.raises(OSError, match="bioRxiv"):
        biorxiv_source.BioRxivSource().search("cell")


class FakeSource:
    query_hint = "keywords"

    def __init__(self, name):
        self.name = name

    def search(self, query, limit):
        if query == "offline":
            raise TimeoutError()
        assert limit == 12
        return [Paper(source=self.name, paper_id="42v2", title=self.name,
                      authors=[], abstract=query, published="", url="https://example.org")]


def test_source_routing_verification_and_feedback(monkeypatch, tmp_path):
    def create_agent(*, tools, **kwargs):
        search, inspect = tools

        def invoke(*args, **kwargs):
            assert "failed" in search.invoke(dict(source="one", query="offline"))
            for name in ["one", "two"]:
                data = search.invoke(dict(source=name, query="test", limit=100))
                key = json.loads(data)["results"][0]["paper_id"]
                assert key == f"{name}:42v2"
                assert json.loads(inspect.invoke(dict(paper_id=key)))["title"] == name
            choices = [dict(paper_id=key, why_recommended="fit", technical_interest="idea")
                       for key in ["unknown", "two:42v2", "two:42v2", "one:42v2"]]
            return {"structured_response": dict(research_overview="test", choices=choices)}

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(agents, "create_agent", create_agent)
    agent = agents.ResearchAgent(None, [FakeSource("one"), FakeSource("two")])
    _, papers = agent.run("topic", Profile(), [], 2)
    assert [rec.paper.source for rec in papers] == ["two", "one"]
    store = LocalStore(tmp_path)
    store.save_run(StoredRun(run_id="a", created_at="", topic="test", papers=papers, report_path=""))
    store.add_feedback("two:42v2", "up")
    assert store.feedback()[0].key == "two:42v2"


def test_reject_ambiguous_sources():
    with pytest.raises(ValueError):
        agents.ResearchAgent(None, [FakeSource("one"), FakeSource("one")])
