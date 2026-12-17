"""Contract for searchable paper providers."""

from typing import Protocol

from .models import Paper


class PaperSource(Protocol):
    name: str
    query_hint: str

    def search(self, query: str, limit: int = 8) -> list[Paper]:
        """Return papers with stable, source-local IDs."""
        ...
