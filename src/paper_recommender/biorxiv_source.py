"""Search recent submissions from the official bioRxiv feed."""

import json
import re
from datetime import date, timedelta
from urllib.parse import quote
from urllib.request import Request, urlopen

from .models import Paper


class BioRxivSource:
    name = "biorxiv"
    generate_query = True
    query_hint = (
        "Recent bioRxiv submissions only. Use one or two keywords. "
        "All keywords must occur in the title, abstract or category."
    )
    endpoint = "https://api.biorxiv.org/details/biorxiv"

    def __init__(self, *, days: int | None = None) -> None:
        if days is not None and days < 1:
            raise ValueError("days must be positive")
        self.days = days if days is not None else 2

    def _fetch(self, path: str) -> list[dict]:
        request = Request(
            f"{self.endpoint}/{path}",
            headers={"Accept": "application/json", "Cache-Control": "no-cache, no-store"},
        )
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.load(response)
            status = payload["messages"][0]["status"]
            rows = payload["collection"]
            if not isinstance(rows, list):
                raise ValueError("invalid collection")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise OSError("Invalid bioRxiv response") from exc
        if status != "ok":
            raise OSError(f"bioRxiv API error: {status}")

        return rows

    def _paper(self, row: dict) -> Paper | None:
        if not isinstance(row, dict) or not all(row.get(k) for k in ("doi", "title", "abstract", "date")):
            return None
        if str(row.get("server", self.name)).lower() != self.name:
            return None
        try:
            # Some API records omit leading zeroes on month or day.
            posted = date(*map(int, row["date"].split("-")))
        except (ValueError, TypeError, AttributeError, OverflowError):
            return None
        doi = row["doi"].lower()
        return Paper(
            source=self.name,
            paper_id=doi,
            title=" ".join(row["title"].split()),
            authors=[a.strip() for a in (row.get("authors") or "").split(";") if a.strip()],
            abstract=" ".join(row["abstract"].split()),
            published=posted.isoformat(),
            url=f"https://doi.org/{doi}",
            categories=[row["category"]] if row.get("category") else [],
        )

    def get_by_id(self, doi: str) -> Paper | None:
        """Look up a linked preprint regardless of its original publication date."""
        doi = doi.strip().lower()
        rows = self._fetch(f"{quote(doi)}/na/json")
        matches = [paper for row in rows if (paper := self._paper(row)) and paper.paper_id == doi]
        return max(matches, key=lambda paper: paper.published, default=None)

    def search(self, query: str, limit: int = 8) -> list[Paper]:
        terms = set(re.findall(r"\w+", query.casefold()))
        if not terms:
            raise ValueError("A bioRxiv query cannot be empty")
        today = date.today()
        # bioRxiv records have calendar dates, and both endpoints are inclusive.
        start = today - timedelta(days=self.days - 1)
        rows = self._fetch(f"{start}/{today}/0/json")
        matches = {}
        for row in rows:
            paper = self._paper(row)
            if paper is None or not start <= date.fromisoformat(paper.published) <= today:
                continue
            text = " ".join([paper.title, paper.abstract, *paper.categories])
            if terms.issubset(re.findall(r"\w+", text.casefold())):
                matches.setdefault(paper.paper_id, paper)
        return list(matches.values())[:max(1, min(limit, 12))]
