"""Search recent submissions from the official bioRxiv feed."""

import json
import re
from datetime import date, timedelta
from urllib.request import Request, urlopen

from .models import Paper


class BioRxivSource:
    name = "biorxiv"
    query_hint = (
        "Recent bioRxiv submissions only. Use one or two keywords. "
        "All keywords must occur in the title, abstract or category."
    )
    endpoint = "https://api.biorxiv.org/details/biorxiv"

    def _papers(self) -> list[Paper]:
        """Fetch one live page for yesterday and today on each search."""
        today = date.today()
        yesterday = today - timedelta(days=1)
        request = Request(
            f"{self.endpoint}/{yesterday}/{today}/0/json",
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

        papers = {}
        for row in rows:
            if not isinstance(row, dict) or row.get("date") not in {str(yesterday), str(today)}:
                continue
            if not row.get("doi") or not row.get("title") or not row.get("abstract"):
                continue
            doi = row["doi"].lower()
            papers.setdefault(doi, Paper(
                source=self.name,
                paper_id=doi,
                title=" ".join(row["title"].split()),
                authors=[a.strip() for a in row.get("authors", "").split(";") if a.strip()],
                abstract=" ".join(row["abstract"].split()),
                published=row["date"],
                url=f"https://doi.org/{doi}",
                categories=[row["category"]] if row.get("category") else [],
            ))
        return list(papers.values())

    def search(self, query: str, limit: int = 8) -> list[Paper]:
        terms = set(re.findall(r"\w+", query.casefold()))
        if not terms:
            raise ValueError("A bioRxiv query cannot be empty")
        matches = []
        for paper in self._papers():
            text = " ".join([paper.title, paper.abstract, *paper.categories])
            if terms.issubset(re.findall(r"\w+", text.casefold())):
                matches.append(paper)
        return matches[:max(1, min(limit, 12))]
