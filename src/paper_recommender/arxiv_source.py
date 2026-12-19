"""arXiv search adapter."""

from __future__ import annotations

import re

import arxiv

from .models import Paper


def canonical_id(value: str) -> str:
    """Normalize a versioned arXiv URL/ID to a versionless ID."""
    value = value.strip().rstrip("/")
    # Legacy arXiv IDs contain a slash (e.g. hep-th/9901001), so keep
    # everything following /abs/ rather than just the last URL segment.
    for marker in ("/abs/", "/pdf/"):
        if marker in value:
            value = value.split(marker, 1)[1]
            break
    if value.startswith("arXiv:"):
        value = value[len("arXiv:"):]
    value = value.removesuffix(".pdf")
    return re.sub(r"v\d+$", "", value)


class ArxivSource:
    name = "arxiv"
    query_hint = 'Use phrases or arXiv syntax such as cat:cs.LG or ti:"diffusion".'

    def __init__(self) -> None:
        # arxiv.py respects a polite delay between API requests.
        self.client = arxiv.Client(page_size=20, delay_seconds=3.0, num_retries=2)

    def search(self, query: str, limit: int = 8) -> list[Paper]:
        """Retrieve recent arXiv results for query, respecting a strict size bound.

        Examples: all:"representation learning", cat:cs.LG, ti:"diffusion".
        Plain natural-language queries are interpreted as an all-field phrase.
        """
        query = query.strip()
        if not query:
            raise ValueError("An arXiv query cannot be empty")
        limit = max(1, min(limit, 12))
        if not re.search(r"\b(all|ti|au|abs|cat|id|jr|co):", query, flags=re.I):
            query = f'all:"{query.replace(chr(34), "").strip()}"'
        search = arxiv.Search(
            query=query,
            max_results=limit,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )
        return [self._paper(result) for result in self.client.results(search)]

    def get_by_id(self, paper_id: str) -> Paper | None:
        pid = canonical_id(paper_id)
        search = arxiv.Search(id_list=[pid], max_results=1)
        try:
            result = next(iter(self.client.results(search)), None)
        except arxiv.ArxivError as exc:
            raise OSError(f"arXiv lookup failed for {pid}") from exc
        if result is None or canonical_id(result.entry_id) != pid:
            return None
        return self._paper(result)

    def _paper(self, result: arxiv.Result) -> Paper:
        pid = canonical_id(result.entry_id)
        return Paper(
            source=self.name, paper_id=pid,
            title=" ".join(result.title.split()),
            authors=[str(author) for author in result.authors],
            abstract=" ".join(result.summary.split()),
            published=result.published.date().isoformat(),
            url=f"https://arxiv.org/abs/{pid}",
            categories=list(result.categories),
        )
