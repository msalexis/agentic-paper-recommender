"""Search recent submissions from the official bioRxiv feed."""

import json
import re
from datetime import date, timedelta
from urllib.parse import quote
from urllib.request import Request, urlopen

from .models import Paper


class BioRxivSource:
    name = "biorxiv"
    query_hint = (
        "Recent bioRxiv submissions only. Use one or two keywords. "
        "All keywords must occur in the title, abstract or category."
    )
    endpoint = "https://api.biorxiv.org/details/biorxiv"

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
        doi = row["doi"].lower()
        return Paper(
            source=self.name,
            paper_id=doi,
            title=" ".join(row["title"].split()),
            authors=[a.strip() for a in (row.get("authors") or "").split(";") if a.strip()],
            abstract=" ".join(row["abstract"].split()),
            published=row["date"],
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
        yesterday = today - timedelta(days=1)
        rows = self._fetch(f"{yesterday}/{today}/0/json")
        matches = {}
        for row in rows:
            paper = self._paper(row)
            if paper is None or paper.published not in {str(yesterday), str(today)}:
                continue
            text = " ".join([paper.title, paper.abstract, *paper.categories])
            if terms.issubset(re.findall(r"\w+", text.casefold())):
                matches.setdefault(paper.paper_id, paper)
        return list(matches.values())[:max(1, min(limit, 12))]
