from datetime import datetime

import pytest

from paper_recommender.models import Paper, Recommendation, StoredRun
from paper_recommender.store import LocalStore


def example_paper():
    return Paper(
        arxiv_id="2601.01234", title="Interesting Mathematical Paper",
        authors=["A. Researcher"], abstract="A useful mathematical result.",
        published="2026-01-03", url="https://arxiv.org/abs/2601.01234",
    )


def test_store_profile_and_feedback_persist(tmp_path):
    store = LocalStore(tmp_path)
    assert store.profile().topics
    store.save_run(StoredRun(
        run_id="abc", created_at="2026-01-01T12:00:00+00:00", topic="math",
        papers=[Recommendation(
            paper=example_paper(), why_recommended="Useful", technical_interest="Math"
        )], report_path="/tmp/report.md",
    ))
    record = store.add_feedback("https://arxiv.org/abs/2601.01234v2", "up", "I like the math")
    assert record.arxiv_id == "2601.01234"
    reopened = LocalStore(tmp_path)
    assert reopened.feedback()[0].reason == "I like the math"
    assert reopened.runs()[0].papers[0].paper.title == "Interesting Mathematical Paper"


def test_store_rejects_unknown_paper(tmp_path):
    store = LocalStore(tmp_path)
    with pytest.raises(ValueError, match="not in your recommendation history"):
        store.add_feedback("2501.09999", "up")


def test_digest_names_preserve_reports_from_same_second(tmp_path):
    store = LocalStore(tmp_path)
    created_at = datetime.fromisoformat("2026-12-18T21:05:50.994425-05:00")
    first = store.save_report("first", created_at)
    second = store.save_report("second", created_at)
    assert first == tmp_path / "reports" / "digest_2026-12-18_21-05-50.md"
    assert second.name == "digest_2026-12-18_21-05-50_2.md"
    assert first.read_text() == "first"
    assert second.read_text() == "second"


def save_recommendation(store, paper, run_id):
    store.save_run(StoredRun(
        run_id=run_id, created_at="2026-01-01", topic="example", report_path="",
        papers=[Recommendation(paper=paper, why_recommended="Useful", technical_interest="Method")],
    ))


@pytest.mark.parametrize("value", [
    "https://doi.org/10.1158/1078-0432.ccr-26-1889",
    "https://dx.doi.org/10.1158%2F1078-0432.CCR-26-1889?tracking=1#abstract",
    "10.1158/1078-0432.ccr-26-1889",
    "doi:10.1158/1078-0432.ccr-26-1889",
    "x:doi:10.1158/1078-0432.ccr-26-1889",
])
def test_doi_feedback_uses_saved_x_identity_once(tmp_path, value):
    store = LocalStore(tmp_path)
    doi = "10.1158/1078-0432.ccr-26-1889"
    paper = example_paper().model_copy(update={
        "source": "x", "paper_id": f"doi:{doi}", "url": f"https://doi.org/{doi}",
    })
    save_recommendation(store, paper, "one")
    save_recommendation(store, paper, "two")
    store.add_feedback(value, "up", "Useful")
    rating, = store.feedback()
    assert rating.key == paper.key and rating.reason == "Useful"
    with pytest.raises(ValueError, match="not in your recommendation history"):
        LocalStore(tmp_path / "another").add_feedback(value, "up")


def test_feedback_ambiguous_doi_requires_specific_key(tmp_path):
    store = LocalStore(tmp_path)
    doi = "10.1101/123456"
    direct = example_paper().model_copy(update={
        "source": "biorxiv", "paper_id": doi, "url": f"https://doi.org/{doi}",
    })
    linked = direct.model_copy(update={"source": "x", "paper_id": direct.key})
    save_recommendation(store, direct, "one")
    save_recommendation(store, linked, "two")
    with pytest.raises(ValueError, match="Multiple recommendations"):
        store.add_feedback(direct.url, "up")
    assert not store.feedback()
    assert store.add_feedback(linked.key, "down").key == linked.key
