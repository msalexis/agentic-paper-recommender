from datetime import datetime, timezone
from types import SimpleNamespace

from paper_recommender.arxiv_source import ArxivSource, canonical_id


def test_canonical_id():
    assert canonical_id("https://arxiv.org/abs/2510.12345v2") == "2510.12345"
    assert canonical_id("hep-th/9901001v3") == "hep-th/9901001"
    assert canonical_id("https://arxiv.org/abs/hep-th/9901001v2") == "hep-th/9901001"


def test_search_maps_api_results_without_network():
    fixture = SimpleNamespace(
        entry_id="https://arxiv.org/abs/2601.01234v1",
        title="A  Paper\n on Geometry", summary="First line\n second line",
        authors=["Alice", "Bob"],
        published=datetime(2026, 1, 10, tzinfo=timezone.utc),
        categories=["math.DG"],
    )
    class FakeClient:
        def results(self, search):
            assert search.max_results == 2
            yield fixture

    source = ArxivSource()
    source.client = FakeClient()
    papers = source.search("geometry", limit=2)
    assert papers[0].arxiv_id == "2601.01234"
    assert papers[0].title == "A Paper on Geometry"
    assert papers[0].authors == ["Alice", "Bob"]
    assert papers[0].url.endswith("2601.01234")
