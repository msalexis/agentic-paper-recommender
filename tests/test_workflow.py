from paper_recommender.models import Paper, Recommendation, ResearchResult
from paper_recommender.workflow import build_workflow


class FakeResearcher:
    def run(self, topic, profile, feedback, max_papers):
        assert topic == "geometry"
        assert profile.topics == ["geometry"]
        assert max_papers == 3
        return ResearchResult(evaluations=[], searches=[], recommendations=[Recommendation(
            paper=Paper(
                arxiv_id="2602.01234", title="A Geometry Paper",
                authors=["B. Mathematician"], abstract="We prove a result.",
                published="2026-02-01", url="https://arxiv.org/abs/2602.01234",
            ),
            why_recommended="Fits", technical_interest="Proof method",
        )])


class FakeWriter:
    def run(self, topic, profile, recommendations):
        assert profile.topics == ["geometry"]
        assert recommendations[0].paper.arxiv_id == "2602.01234"
        return "# Digest\nA geometry paper."


def test_two_agent_handoff_without_network_or_api_key():
    graph = build_workflow(FakeResearcher(), FakeWriter())
    result = graph.invoke({
        "topic": "geometry", "max_papers": 3,
        "profile": {"topics": ["geometry"], "what_i_value": [], "avoid": []},
        "feedback": [],
    })
    assert result["report"].startswith("# Digest")
    assert result["recommendations"][0]["paper"]["title"] == "A Geometry Paper"
