"""Offline researcher and writer responses at the LangChain boundary."""

import json
from types import SimpleNamespace

import pytest

from paper_recommender import agents


@pytest.fixture
def offline_agents(monkeypatch):
    calls = []

    def create(*, tools, **kwargs):
        assert tools == []

        def invoke(inputs, **kwargs):
            data = json.loads(inputs["messages"][0]["content"])
            calls.append(data)
            if "verified_recommendations" in data:
                return {"structured_response": {"markdown": "# Digest"}}
            if "candidates" not in data:
                return {"structured_response": {"query": "learning"}}
            rows = [
                dict(candidate_id=c["candidate_id"], topic_relevance=8, profile_alignment=7,
                     technical_interest=6, novelty_potential=5, rationale="Fits", takeaway="Idea")
                for c in reversed(data["candidates"])
            ]
            return {"structured_response": {"evaluations": rows}}

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(agents, "create_agent", create)
    return calls
