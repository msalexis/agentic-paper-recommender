"""Source-independent evaluation and auditable, deterministic selection."""

from collections.abc import Callable
from itertools import groupby

from .models import CandidateEvaluation, EvaluationBatch, Paper, RankedCandidate, Recommendation


class EvaluationError(RuntimeError):
    """A complete, valid set of evaluations could not be obtained."""


BATCH_SIZE = 8
MIN_RELEVANCE = 5


def _work_id(paper: Paper) -> str:
    # X embeds the verified provider and native ID. Do not guess from titles.
    return paper.paper_id if paper.source == "x" else f"{paper.source}:{paper.paper_id}"


def _score(evaluation: CandidateEvaluation) -> float:
    return (
        40 * evaluation.topic_relevance
        + 35 * evaluation.profile_alignment
        + 15 * evaluation.technical_interest
        + 10 * evaluation.novelty_potential
    ) / 100


def _interactions(paper: Paper) -> int | None:
    social = paper.social
    if social and any(v is not None for v in (social.likes, social.reposts, social.replies, social.quotes)):
        return social.interactions
    return None


def _evaluate_all(
    candidates: list[dict], evaluate: Callable[[list[dict]], EvaluationBatch],
) -> list[CandidateEvaluation]:
    scores = []
    for start in range(0, len(candidates), BATCH_SIZE):
        batch = candidates[start:start + BATCH_SIZE]
        expected = {item["candidate_id"] for item in batch}
        # A malformed set cannot silently turn a skipped paper into a rejection.
        for _ in range(2):
            rows = evaluate(batch).evaluations
            if len(rows) == len(expected) and {row.candidate_id for row in rows} == expected:
                scores.extend(rows)
                break
        else:
            raise EvaluationError(f"Expected one evaluation per candidate in batch {sorted(expected)}")
    return scores


def rank_papers(
    papers: list[Paper], max_papers: int, evaluate: Callable[[list[dict]], EvaluationBatch],
) -> tuple[list[Recommendation], list[RankedCandidate]]:
    groups: dict[str, dict[str, Paper]] = {}
    for paper in papers:
        groups.setdefault(_work_id(paper), {})[paper.key] = paper

    # Use stable order independent of retrieval sequence. Keep X attribution when
    # the same work was also returned by an academic search.
    records = {}
    candidates = []
    for index, work in enumerate(sorted(groups), 1):
        copies = groups[work]
        paper = max(copies.values(), key=lambda p: p.social is not None)
        records[index] = paper, sorted(copies)
        candidates.append({"candidate_id": index, "title": paper.title, "abstract": paper.abstract})

    scores = _evaluate_all(candidates, evaluate)

    def order(row: CandidateEvaluation):
        return (
            row.topic_relevance >= MIN_RELEVANCE, _score(row), row.profile_alignment,
            row.topic_relevance, row.technical_interest,
        )

    scores.sort(key=lambda row: (*order(row), -row.candidate_id), reverse=True)
    ranked = []
    selected = []
    for _, ties in groupby(scores, key=order):
        tied = list(ties)
        # Missing social data must not be treated as zero engagement.
        if len(tied) > 1:
            counts = {row.candidate_id: _interactions(records[row.candidate_id][0]) for row in tied}
            if None not in counts.values():
                tied.sort(key=lambda row: counts[row.candidate_id], reverse=True)
        for row in tied:
            paper, aliases = records[row.candidate_id]
            if row.topic_relevance < MIN_RELEVANCE:
                decision = f"Below topic relevance minimum of {MIN_RELEVANCE}/10"
            elif len(selected) >= max_papers:
                decision = f"Outside the top {max_papers}"
            else:
                decision = "Selected"
                selected.append(Recommendation(
                    paper=paper, why_recommended=row.rationale, technical_interest=row.takeaway,
                ))
            ranked.append(RankedCandidate(
                **row.model_dump(), paper_id=paper.key, title=paper.title, discovered_as=aliases,
                rank=len(ranked) + 1, score=_score(row), selected=decision == "Selected", decision=decision,
            ))
    return selected, ranked
