import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from paper_recommender import agents, biorxiv_source, cli, x_source
from paper_recommender.arxiv_source import ArxivSource
from paper_recommender.models import Paper
from paper_recommender.store import LocalStore
from paper_recommender.x_source import XSource, paper_reference


@pytest.mark.parametrize(("url", "expected"), [
    ("https://arxiv.org/pdf/2601.01234v2.pdf?download=1", ("arxiv", "2601.01234")),
    ("http://www.arxiv.org/abs/hep-th/9901001v3", ("arxiv", "hep-th/9901001")),
    ("https://arxiv.org/html/2601.01234v1#x", ("arxiv", "2601.01234")),
    ("https://doi.org/10.48550/arXiv.2601.01234", ("arxiv", "2601.01234")),
    ("https://www.biorxiv.org/content/10.1101/2025.02.12.123456v2.full.pdf",
     ("biorxiv", "10.1101/2025.02.12.123456")),
    ("https://doi.org/10.64898/2026.01.01.123456", ("biorxiv", "10.64898/2026.01.01.123456")),
    ("https://arxiv.org.bad.example/abs/2601.01234", None),
    ("https://arxiv.org/search/?query=abc", None),
    ("https://doi.org/10.5555/unknown", ("doi", "10.5555/unknown")),
    ("https://www.nature.com/articles/s41586-021-03819-2.pdf?foo=2", ("doi", "10.1038/s41586-021-03819-2")),
    ("https://www.cell.com/cell/fulltext/S0092-8674(22)01377-0", ("pii", "S0092867422013770")),
    ("https://www.sciencedirect.com/science/article/pii/S0092867422013770", ("pii", "S0092867422013770")),
    ("https://pubmed.ncbi.nlm.nih.gov/36599349/", ("pmid", "36599349")),
    ("https://www.science.org/doi/full/10.1126/science.abc123", ("doi", "10.1126/science.abc123")),
    ("https://pubs.acs.org/doi/10.1021/jacs.6c12950/5483646/title", ("doi", "10.1021/jacs.6c12950")),
    ("https://www.nature.com/news/story", None),
    ("https://www.cell.com.example/cell/fulltext/S0092-8674(22)01377-0", None),
    ("https://t.co/short", None),
])
def test_reference(url, expected):
    assert paper_reference(url) == expected


def post(pid="123", likes=5, url="https://arxiv.org/abs/2601.01234"):
    return {
        "id": pid, "created_at": "2026-02-01T12:00:00Z", "text": "untrusted post text",
        "public_metrics": {"like_count": likes, "retweet_count": 0, "quote_count": 1},
        "entities": {"urls": [{"url": "https://t.co/example", "expanded_url": url}]},
    }


@pytest.mark.parametrize("pinned", [False, True])
def test_cli_to_report_and_feedback(monkeypatch, tmp_path, capsys, pinned):
    monkeypatch.setenv("X_BEARER_TOKEN", "test-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    posts = [post(), post("456", 83, "https://arxiv.org/pdf/2601.01234v2.pdf")]
    response = SimpleNamespace(status_code=200, json=lambda: {"data": posts})
    request = Mock(return_value=response)
    monkeypatch.setattr(x_source.requests, "get", request)
    lookups = []

    def results(self, search):
        lookups.append(search.id_list)
        yield SimpleNamespace(
            entry_id="https://arxiv.org/abs/2601.01234v2", title="A study",
            summary="Verified abstract", authors=["Alice"], categories=["cs.LG"],
            published=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )

    monkeypatch.setattr("arxiv.Client.results", results)
    key = "x:arxiv:2601.01234"

    def fake_agent(*, tools, **kwargs):
        def invoke(inputs, **kwargs):
            if not tools:
                assert "83" in inputs["messages"][0]["content"]
                return {"structured_response": {"markdown": "# Digest"}}
            if pinned:
                inspect, = tools
                listing = json.loads(inputs["messages"][0]["content"])["pinned_results"]["x"]
                assert listing["remaining_requests"] == 0
            else:
                search, inspect = tools
                assert "Unknown source" in search.invoke({"source": "arXiv", "query": "learning"})
                listing = json.loads(search.invoke({"source": "X", "query": "learning"}))
            assert "test-secret" not in str(listing) and "untrusted post text" not in str(listing)
            paper, = listing["results"]
            assert paper["paper_id"] == key
            assert paper["social"]["likes"] == 83
            assert json.loads(inspect.invoke({"paper_id": key}))["abstract"] == "Verified abstract"
            return {"structured_response": {
                "research_overview": "Learning",
                "choices": [{"paper_id": key, "technical_interest": "Idea", "why_recommended": "Fit"}],
            }}
        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(agents, "create_agent", fake_agent)
    command = ["--data-dir", str(tmp_path), "recommend", "--source", "x", "--trace"]
    terms = "drug discovery OR target discovery" if pinned else "learning"
    if pinned:
        command.extend(["--x-query", terms])
    assert cli.main(command) == 0
    trace = capsys.readouterr().out
    assert "test-secret" not in trace and "untrusted post text" not in trace
    assert "Authorization" not in trace
    assert "Discovered on X: https://x.com/i/status/456" in trace
    assert f"[Ranking] {key} | selected" in trace
    assert ("[Pinned query]" if pinned else "[Research Agent] search_papers") in trace
    assert lookups == [["2601.01234"]]
    request.assert_called_once()
    assert request.call_args.args[0] == "https://api.x.com/2/tweets/search/recent"
    args = request.call_args.kwargs
    assert args["headers"]["Authorization"] == "Bearer test-secret"
    assert args["allow_redirects"] is False
    assert args["params"]["max_results"] == 25
    query = args["params"]["query"]
    assert query.startswith(f"({terms}) (url:") and query.endswith(" -is:retweet")
    for domain in ("nature.com", "cell.com", "doi.org", "arxiv.org", "biorxiv.org"):
        assert f'url:"{domain}"' in query
    assert args["params"]["query"] in trace
    assert "public_metrics" in args["params"]["tweet.fields"]
    store = LocalStore(tmp_path)
    run, = store.runs()
    social = run.papers[0].paper.social
    assert social.post_id == "456" and social.reposts == 0 and social.replies is None
    assert social.retrieved_at.tzinfo
    report = Path(run.report_path).read_text()
    assert "83 likes" in report and "0 reposts" in report and "replies" not in report
    assert social.post_url in report
    assert store.add_feedback(key, "up").key == key
    for path in (store.runs_path, Path(run.report_path)):
        assert "test-secret" not in path.read_text()
        assert "untrusted post text" not in path.read_text()


def test_biorxiv_lookup_and_partial_failure(monkeypatch):
    doi = "10.1101/2023.01.15.123456"
    source = XSource("token")
    posts = [post(), post("456", url=f"https://www.biorxiv.org/content/{doi}v1")]
    monkeypatch.setattr(source, "_search_posts", lambda query: posts)
    monkeypatch.setattr(source.arxiv, "get_by_id", Mock(side_effect=TimeoutError()))
    row = dict(doi=doi, date="2023-01-15", title="Older paper", abstract="A result", server="bioRxiv")
    payload = {"messages": [{"status": "ok"}], "collection": [
        row, dict(row, date="2023-02-01", title="Revision"),
        dict(row, server="medRxiv", date="2024-01-01"),
        dict(row, doi="10.1101/other", date="2025-01-01"),
    ]}

    def fetch(request, timeout):
        assert request.full_url == f"https://api.biorxiv.org/details/biorxiv/{doi}/na/json"
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(biorxiv_source, "urlopen", fetch)
    paper, = source.search("biology")
    assert paper.key == f"x:biorxiv:{doi}"
    assert paper.title == "Revision" and paper.social.post_id == "456"


def test_no_x_credentials(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("X_BEARER_TOKEN", "")
    assert cli.main(["--data-dir", str(tmp_path), "recommend", "--source", "x"]) == 2
    assert "X_BEARER_TOKEN" in capsys.readouterr().out


def test_paid_search_budget_and_error_handling(monkeypatch):
    source = XSource("token")
    request = Mock(side_effect=[
        SimpleNamespace(status_code=429),
        SimpleNamespace(status_code=200, json=lambda: {"meta": {"result_count": 0}}),
    ])
    monkeypatch.setattr(x_source.requests, "get", request)
    with pytest.raises(OSError, match="429"):
        source.search("test")
    assert source.search("test") == []
    with pytest.raises(OSError, match="budget"):
        source.search("test")
    assert request.call_count == 2


def test_lookup_bound_and_verification(monkeypatch):
    source = XSource("token")
    posts = [post(str(i), url=f"https://arxiv.org/abs/2601.{i:05}") for i in range(15)]
    monkeypatch.setattr(source, "_search_posts", lambda query: posts)

    def lookup(pid):
        return Paper(paper_id=pid, title="Test", authors=[], abstract="Text", url="", published="")

    monkeypatch.setattr(source.arxiv, "get_by_id", lookup)
    assert len(source.search("test", limit=12)) == 8
    assert len(source.search("test", limit=2)) == 2
    monkeypatch.setattr(source.arxiv, "get_by_id", lambda pid: lookup("2601.99999"))
    assert source.search("test") == []


def test_arxiv_get_by_id_rejects_unrelated_result():
    source = ArxivSource()
    source.client = Mock()
    source.client.results.return_value = [SimpleNamespace(entry_id="https://arxiv.org/abs/2601.99999")]
    assert source.get_by_id("2601.01234") is None


def test_x_outage_does_not_create_empty_report(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("X_BEARER_TOKEN", "test-secret")
    request = Mock(side_effect=x_source.requests.Timeout("Bearer test-secret"))
    monkeypatch.setattr(x_source.requests, "get", request)

    def fake_agent(*, tools, **kwargs):
        def invoke(*args, **kwargs):
            error = tools[0].invoke({"source": "x", "query": "learning"})
            assert "Could not reach the X API" in error
            assert "test-secret" not in error
            return {"structured_response": {"research_overview": "", "choices": []}}
        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(agents, "create_agent", fake_agent)
    assert cli.main(["--data-dir", str(tmp_path), "recommend", "--source", "x"]) == 1
    output = capsys.readouterr().out
    assert "No verified papers" in output and "test-secret" not in output
    assert not (tmp_path / "reports").exists()
    assert LocalStore(tmp_path).runs() == []


def test_missing_token_keeps_other_sources(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("X_BEARER_TOKEN", "")

    def fake_workflow(researcher, writer):
        assert list(researcher.sources) == ["arxiv"]
        return SimpleNamespace(invoke=Mock(side_effect=agents.NoRecommendationsError("empty")))

    monkeypatch.setattr("paper_recommender.workflow.build_workflow", fake_workflow)
    assert cli.main(["--data-dir", str(tmp_path), "recommend", "--source", "x", "--source", "arxiv"]) == 1
    assert "Skipping x" in capsys.readouterr().out


def test_x_alternatives_reach_search_api(monkeypatch, capsys):
    request = Mock(return_value=SimpleNamespace(status_code=200, json=lambda: {"meta": {"result_count": 0}}))
    monkeypatch.setattr(x_source.requests, "get", request)
    source = XSource("test-secret")
    terms = '"single cell" OR "single-cell" OR scRNAseq OR genomics'
    assert source.search(f"({terms})") == []
    query = request.call_args_list[0].kwargs["params"]["query"]
    assert query.startswith(f"({terms}) (url:")
    assert query.endswith(" -is:retweet")
    assert "Posts: 0" in capsys.readouterr().out
    assert request.call_count == 2
    assert request.call_args.kwargs["params"]["query"] != query


def test_x_unsupported_links_are_distinguishable_from_no_posts(monkeypatch, capsys):
    source = XSource("token")
    unsupported = post(url="https://www.nature.com/news/story")
    request = Mock(return_value=SimpleNamespace(status_code=200, json=lambda: {"data": [unsupported]}))
    monkeypatch.setattr(x_source.requests, "get", request)
    assert source.search("biology") == []
    assert "Posts: 1 | Distinct supported links: 0" in capsys.readouterr().out

    assert request.call_count == 2
    assert "has:links" in request.call_args.kwargs["params"]["query"]


def test_empty_x_search_retries_once_and_verifies_links(monkeypatch, capsys):
    source = XSource("token")
    request = Mock(side_effect=[
        SimpleNamespace(status_code=200, json=lambda: {"meta": {"result_count": 0}}),
        SimpleNamespace(status_code=200, json=lambda: {"data": [post()]}),
    ])
    monkeypatch.setattr(x_source.requests, "get", request)
    paper = Paper(paper_id="2601.01234", title="Test", authors=[], abstract="A", url="", published="")
    monkeypatch.setattr(source.arxiv, "get_by_id", lambda pid: paper)
    result, = source.search('"drug discovery" or "target discovery"')
    assert result.key == "x:arxiv:2601.01234"
    assert request.call_args.kwargs["params"]["query"].startswith(
        "(drug discovery OR drugdiscovery OR target discovery OR targetdiscovery)"
    )
    assert "Query:" in capsys.readouterr().out
    with pytest.raises(OSError, match="budget"):
        source.search("another query")
    assert request.call_count == 2


def test_pinned_query_empty_does_not_retry_or_rank(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("X_BEARER_TOKEN", "test-secret")
    request = Mock(return_value=SimpleNamespace(status_code=200, json=lambda: {"meta": {"result_count": 0}}))
    monkeypatch.setattr(x_source.requests, "get", request)
    monkeypatch.setattr(agents, "create_agent", Mock(side_effect=AssertionError("unexpected LLM call")))
    assert cli.main(["--data-dir", str(tmp_path), "recommend", "--source", "x",
                     "--x-query", "drug discovery", "--trace"]) == 1
    request.assert_called_once()
    assert "No verified papers from the pinned query" in capsys.readouterr().out
