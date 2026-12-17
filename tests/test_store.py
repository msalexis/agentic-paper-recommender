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
    import pytest
    store = LocalStore(tmp_path)
    with pytest.raises(ValueError, match="not in your recommendation history"):
        store.add_feedback("2501.09999", "up")
