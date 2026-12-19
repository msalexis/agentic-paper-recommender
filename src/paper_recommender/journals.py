"""Verify journal links using identifier lookups, never post-supplied web pages."""

import re
from html import unescape
from urllib.parse import quote
from xml.etree import ElementTree

import requests

from .models import Paper


def journal_reference(host: str, path: str) -> tuple[str, str] | None:
    """Extract a DOI, Elsevier publisher item identifier (PII), or PubMed ID."""
    if host == "nature.com":
        match = re.fullmatch(r"/articles/([a-z0-9-]+)(?:\.pdf)?", path, re.I)
        if match:
            return "doi", "10.1038/" + match[1].lower()
    if host in {"cell.com", "sciencedirect.com"}:
        match = re.search(r"/(?:fulltext|abstract|pdf|pii|fulltextPDF)/(S[0-9()Xx-]+)(?:\.pdf)?$", path)
        if match:
            pii = re.sub(r"[-()]", "", match[1]).upper()
            if re.fullmatch(r"S[0-9X]{16}", pii):
                return "pii", pii
    if host == "pubmed.ncbi.nlm.nih.gov" and re.fullmatch(r"/[0-9]+", path):
        return "pmid", path[1:]
    # Science, PNAS, Wiley, Springer and other publishers embed DOIs in paths.
    match = re.search(r"/(10\.[0-9]{4,9}/[-._;()/:a-z0-9]+)$", path, re.I)
    if not match:
        return None
    doi = match[1].lower()
    # ACS sometimes appends a numeric article ID and title slug after the DOI.
    if doi.startswith("10.1021/"):
        doi = "/".join(doi.split("/", 2)[:2])
    return "doi", doi


def _text(markup: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]*>", " ", markup)).split())


def _pubmed(identifier: str, *, by_doi: bool) -> tuple[str, str] | None:
    """Return DOI and abstract only when the requested identifier matches."""
    endpoint = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    if by_doi:
        search = requests.get(endpoint + "esearch.fcgi", params={
            "db": "pubmed", "term": f'"{identifier}"[doi]', "retmode": "json", "retmax": 2,
        }, timeout=10)
        search.raise_for_status()
        ids = search.json()["esearchresult"]["idlist"]
        if not ids:
            return None
    else:
        ids = [identifier]
    response = requests.get(endpoint + "efetch.fcgi", params={
        "db": "pubmed", "id": ",".join(ids), "retmode": "xml",
    }, timeout=10)
    response.raise_for_status()
    records = ElementTree.fromstring(response.content)
    for record in records.findall("PubmedArticle"):
        doi = record.findtext('./PubmedData/ArticleIdList/ArticleId[@IdType="doi"]', "").lower()
        pmid = record.findtext("./MedlineCitation/PMID")
        if not doi or (doi if by_doi else pmid) != identifier:
            continue
        parts = record.findall("./MedlineCitation/Article/Abstract/AbstractText")
        return doi, " ".join("".join(part.itertext()) for part in parts).strip()
    return None


def _crossref(kind: str, identifier: str) -> dict | None:
    endpoint = "https://api.crossref.org/works"
    if kind == "pii":
        response = requests.get(endpoint, params={
            "filter": f"alternative-id:{identifier}", "rows": 2,
        }, timeout=10)
        response.raise_for_status()
        results = response.json()["message"]
        matches = [item for item in results["items"] if identifier in item.get("alternative-id", [])]
        return matches[0] if len(matches) == 1 else None

    response = requests.get(f"{endpoint}/{quote(identifier)}", timeout=10)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    item = response.json()["message"]
    return item if item["DOI"].lower() == identifier else None


def journal_paper(kind: str, identifier: str) -> Paper | None:
    """Resolve a supported journal reference to a DOI-keyed record with an abstract."""
    try:
        abstract = ""
        if kind == "pmid":
            record = _pubmed(identifier, by_doi=False)
            if not record:
                return None
            identifier, abstract = record
            kind = "doi"
        item = _crossref(kind, identifier)
        if not item or item.get("type") != "journal-article":
            return None
        doi = item["DOI"].lower()
        title = _text(item["title"][0])
        abstract = abstract or _text(item.get("abstract") or "")
        if not abstract:
            record = _pubmed(doi, by_doi=True)
            if record:
                abstract = record[1]
        if not title or not abstract:
            return None
        authors = [
            author.get("name") or " ".join(filter(None, (author.get("given"), author.get("family"))))
            for author in item.get("author", [])
        ]
        date_parts = item["published"]["date-parts"][0]
        return Paper(
            source="doi", paper_id=doi, title=title, authors=authors, abstract=abstract,
            published="-".join(f"{n:02d}" for n in date_parts),
            url=f"https://doi.org/{doi}",
            journal=_text(item["container-title"][0]),
        )
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, ElementTree.ParseError) as exc:
        raise OSError("Invalid journal metadata response") from exc
