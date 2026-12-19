"""Discover papers linked from public X posts. Never fetch a post-supplied URL."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from threading import Lock
from urllib.parse import unquote, urlsplit

import requests

from .arxiv_source import ArxivSource, canonical_id
from .biorxiv_source import BioRxivSource
from .journals import journal_paper, journal_reference
from .models import Paper, SocialMetadata


_LINK_DOMAINS = (
    "arxiv.org", "biorxiv.org", "doi.org", "nature.com", "cell.com", "sciencedirect.com",
    "pubs.acs.org", "tandfonline.com",
    "pubmed.ncbi.nlm.nih.gov", "science.org", "pnas.org", "link.springer.com", "onlinelibrary.wiley.com",
)
_LINK_FILTER = "(" + " OR ".join(f'url:"{domain}"' for domain in _LINK_DOMAINS) + ")"
_TERM_LIMIT = 512 - len(f"() {_LINK_FILTER} -is:retweet")


def _topic_expression(query: str) -> str:
    """Allow short OR alternatives and quoted phrases, keeping all filters app-controlled."""
    alternatives = []
    for part in re.split(r"\bor\b|[,;]", query, flags=re.IGNORECASE):
        words = re.findall(r"\w+(?:-\w+)*", part)
        if not words:
            continue
        text = " ".join(words)[:_TERM_LIMIT - 2]
        if '"' in part or "-" in text:
            text = f'"{text}"'
        if text not in alternatives:
            if len(" OR ".join([*alternatives, text])) > _TERM_LIMIT:
                break
            alternatives.append(text)
    if not alternatives:
        raise OSError("Supply topic keywords for X search")
    return " OR ".join(alternatives)


def _broader_terms(terms: str) -> str:
    """Relax phrases, retaining two-word context for longer alternatives."""
    variants = []
    for phrase in terms.split(" OR "):
        words = phrase.strip('"').replace("-", " ").split()
        if len(words) > 2:
            variants.extend((" ".join(words[:2]), " ".join(words[-2:])))
        elif len(words) == 2:
            # Keep context ("drug discovery", not "drug OR discovery") and
            # include joined spellings used in hashtags.
            variants.extend((" ".join(words), "".join(words)))
        else:
            variants.append(" ".join(words))
    return _topic_expression(" OR ".join(variants))


def paper_reference(url: str) -> tuple[str, str] | None:
    """Recognize supported paper links, ignoring tracking queries and versions."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    host = parsed.hostname.removeprefix("www.")
    path = unquote(parsed.path).rstrip("/")
    if host in {"doi.org", "dx.doi.org"} and path.lower().startswith("/10.48550/arxiv."):
        host, path = "arxiv.org", "/abs/" + path[len("/10.48550/arxiv."):]
    if host in {"arxiv.org", "export.arxiv.org"} and path.startswith(("/abs/", "/pdf/", "/html/")):
        pid = canonical_id(path.split("/", 2)[2])
        if re.fullmatch(r"(?:[0-9]{4}\.[0-9]{4,5}|[a-zA-Z.-]+/[0-9]{7})", pid):
            return "arxiv", pid
    # medRxiv shares DOI prefixes. Require a matching record from the bioRxiv API.
    if host in {"biorxiv.org", "doi.org", "dx.doi.org"}:
        match = re.fullmatch(
            r"/(?:content/)?(10\.(?:1101|64898)/[0-9]+(?:\.[0-9]+)*)(?:v[0-9]+)?(?:\.(?:full|abstract))?(?:\.pdf)?",
            path,
        )
        if match:
            return "biorxiv", match[1]
    return journal_reference(host, path)


def _references(post: dict) -> Iterator[tuple[str, str]]:
    for entity in post.get("entities", {}).get("urls", []):
        for field in ("expanded_url", "unwound_url", "url"):
            if ref := paper_reference(entity.get(field) or ""):
                yield ref
                break


def _social(post: dict, retrieved_at: datetime) -> SocialMetadata:
    metrics = post.get("public_metrics") or {}
    return SocialMetadata(
        post_id=post["id"],
        post_url=f"https://x.com/i/status/{post['id']}",
        posted_at=post["created_at"],
        retrieved_at=retrieved_at,
        likes=metrics.get("like_count"),
        reposts=metrics.get("retweet_count"),
        replies=metrics.get("reply_count"),
        quotes=metrics.get("quote_count"),
        impressions=metrics.get("impression_count"),
    )


class XSource:
    """Create one instance per recommendation run to bound paid API calls."""

    name = "x"
    generate_query = True
    query_hint = (
        "Search recent posts linking to journal articles and preprints. Start with the topic and a close "
        "synonym or acronym separated by OR. No URLs, filters, or unrelated profile terms. "
        "Submit one search at a time. Empty searches automatically retry when possible. "
        "At most two requests per run including retries and twelve papers per search."
    )
    endpoint = "https://api.x.com/2/tweets/search/recent"
    max_queries = 2
    max_posts = 25
    max_papers = 12

    def __init__(self, bearer_token: str | None = None, *, trace: bool = False, days: int | None = None):
        if days is not None and not 1 <= days <= 7:
            raise ValueError("X recent search supports 1 through 7 days")
        self.days = days
        self.trace = trace
        self._token = (bearer_token or os.getenv("X_BEARER_TOKEN", "")).strip()
        if not self._token or self._token == "your_bearer_token_here":
            raise ValueError("Set X_BEARER_TOKEN in .env to enable --source x")
        self._queries = 0
        self._lock = Lock()
        self.arxiv = ArxivSource()
        self.biorxiv = BioRxivSource()

    @property
    def remaining_requests(self) -> int:
        return self.max_queries - self._queries

    def _search_posts(self, terms: str, *, any_links: bool = False) -> list[dict]:
        links = "has:links" if any_links else _LINK_FILTER
        params = {
            "query": f"({terms}) {links} -is:retweet",
            "tweet.fields": "created_at,entities,public_metrics",
            "max_results": self.max_posts,
        }
        # At the seven-day boundary let X use its default. An explicit timestamp
        # can fall outside the allowed range while the request is in transit.
        if self.days is not None and self.days < 7:
            start = datetime.now(timezone.utc) - timedelta(days=self.days)
            params["start_time"] = start.strftime("%Y-%m-%dT%H:%M:%SZ")
        # Tool calls can run concurrently. Failed attempts also consume the budget.
        with self._lock:
            if self._queries >= self.max_queries:
                raise OSError("X search budget exhausted for this run")
            self._queries += 1
            if self.trace:
                print(f"[X request {self._queries}/{self.max_queries}] GET {self.endpoint} {params}", flush=True)

        try:
            response = requests.get(
                self.endpoint, params=params, timeout=20, allow_redirects=False,
                headers={"Authorization": f"Bearer {self._token}", "Cache-Control": "no-store, no-cache"},
            )
        except requests.RequestException:
            raise OSError("Could not reach the X API") from None
        if response.status_code != 200:
            reason = {
                401: "check X_BEARER_TOKEN",
                402: "check API credits",
                403: "check app permissions",
                429: "rate limit reached",
            }.get(response.status_code, "search failed")
            raise OSError(f"X API HTTP {response.status_code}: {reason}")
        try:
            payload = response.json()
        except ValueError:
            raise OSError("Invalid X API response") from None
        if not isinstance(payload, dict):
            raise OSError("Invalid X API response")
        posts = payload.get("data")
        if isinstance(posts, list):
            return posts[:self.max_posts]
        meta = payload.get("meta")
        if not payload.get("errors") and isinstance(meta, dict) and meta.get("result_count") == 0:
            return []
        raise OSError("X search returned no usable response")

    def search(self, query: str, limit: int = 8) -> list[Paper]:
        terms = _topic_expression(query)
        posts = self._search_posts(terms)
        best = self._linked_posts(posts, terms)
        if not best and self._queries < self.max_queries:
            # Include publisher domains outside the targeted first query.
            retry = terms if posts else _broader_terms(terms)
            print("[X] Retrying across all link domains")
            posts = self._search_posts(retry, any_links=True)
            best = self._linked_posts(posts, retry)
        return self._resolve(best, limit)

    def _linked_posts(self, posts: list[dict], terms: str) -> dict[tuple[str, str], SocialMetadata]:
        retrieved_at = datetime.now(timezone.utc)
        cutoff = retrieved_at - timedelta(days=self.days) if self.days is not None else None
        best: dict[tuple[str, str], SocialMetadata] = {}
        for post in posts:
            try:
                social = _social(post, retrieved_at)
                if cutoff is not None and not cutoff <= social.posted_at <= retrieved_at:
                    if self.trace:
                        print(f"[X post] {social.post_url} outside the requested window")
                    continue
                refs = list(_references(post))
                if self.trace:
                    ids = ", ".join(f"{source}:{pid}" for source, pid in refs)
                    print(f"[X post] {social.posted_at.isoformat()} {social.post_url} -> {ids or 'no supported paper link'}")
                for ref in refs:
                    if ref not in best or social.interactions > best[ref].interactions:
                        best[ref] = social
            except (KeyError, TypeError, AttributeError, ValueError):
                if self.trace:
                    print("[X post] Skipped malformed metadata")
                continue  # Skip malformed posts without losing other papers.

        print(f"[X] Posts: {len(posts)} | Distinct supported links: {len(best)} | Query: {terms}", flush=True)
        return best

    def _resolve(self, best: dict[tuple[str, str], SocialMetadata], limit: int) -> list[Paper]:
        papers = {}
        failed = set()
        # Bound academic requests even for posts containing many links.
        for (source, pid), social in list(best.items())[:self.max_papers]:
            try:
                if source in {"arxiv", "biorxiv"}:
                    provider = self.arxiv if source == "arxiv" else self.biorxiv
                    paper = provider.get_by_id(pid)
                    if paper and (paper.source != source or paper.paper_id != pid):
                        paper = None
                else:
                    paper = journal_paper(source, pid)
            except (OSError, ValueError) as exc:
                if self.trace:
                    print(f"[X lookup] {source}:{pid} failed ({type(exc).__name__})")
                failed.add(source)
                continue
            if paper is None:
                if self.trace:
                    print(f"[X lookup] {source}:{pid} had no matching article with an abstract")
                continue
            if self.trace:
                print(f"[X lookup] {source}:{pid} verified via {social.post_url} | {paper.title}")
            key = f"{paper.source}:{paper.paper_id}"
            if key not in papers or social.interactions > papers[key].social.interactions:
                papers[key] = paper.model_copy(update={
                    "source": self.name, "paper_id": key, "social": social,
                })
            if len(papers) >= max(1, limit):
                break
        if failed and not papers:
            raise OSError(f"X links could not be verified via {', '.join(sorted(failed))}")
        if best:
            print(f"[X] Verified papers returned: {len(papers)}", flush=True)
        return list(papers.values())
