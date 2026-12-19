from unittest.mock import Mock

import pytest

from paper_recommender import journals
from paper_recommender.x_source import XSource

DOI = "10.1016/j.cell.2022.11.001"
PII = "S0092867422013770"
ARTICLE = {
    "type": "journal-article", "DOI": DOI, "alternative-id": [PII],
    "title": ["A study"], "container-title": ["Cell"],
    "published": {"date-parts": [[2023, 1]]},
    "author": [{"family": "Doe", "given": "Jane"}],
}


def response(data):
    result = Mock(status_code=200)
    result.json.return_value = data
    return result


def pubmed_record(doi):
    return Mock(content=f"""<PubmedArticleSet><PubmedArticle>
        <MedlineCitation><PMID>36599349</PMID><Article><Abstract>
        <AbstractText>First <i>part</i>.</AbstractText><AbstractText>Second.</AbstractText>
        </Abstract></Article></MedlineCitation>
        <PubmedData><ArticleIdList><ArticleId IdType="doi">{doi}</ArticleId></ArticleIdList></PubmedData>
        </PubmedArticle></PubmedArticleSet>""".encode())


def test_x_cell_post_to_verified_article(monkeypatch):
    post = {
        "id": "123", "created_at": "2026-12-01T10:00:00Z",
        "entities": {"urls": [{"expanded_url": "https://www.cell.com/cell/fulltext/S0092-8674(22)01377-0"}]},
        "public_metrics": {"like_count": 21},
    }
    request = Mock(side_effect=[
        response({"data": [post]}),
        response({"message": {"items": [ARTICLE]}}),
        response({"esearchresult": {"idlist": ["36599349"]}}),
        pubmed_record(DOI),
    ])
    monkeypatch.setattr(journals.requests, "get", request)
    paper, = XSource("dummy").search("aging")
    assert request.call_args_list[1].kwargs["params"]["filter"] == f"alternative-id:{PII}"
    for call in request.call_args_list[1:]:
        assert "dummy" not in str(call) and "cell.com" not in str(call)
    assert paper.key == f"x:doi:{DOI}"
    assert paper.social.likes == 21
    assert paper.authors == ["Jane Doe"]
    assert paper.journal == "Cell"
    assert paper.published == "2023-01"
    assert paper.abstract == "First part. Second."


def test_nature_abstract_and_mismatched_doi(monkeypatch):
    doi = "10.1038/s41586-021-03819-2"
    article = dict(ARTICLE, DOI=doi, abstract="<jats:p>Test &amp; result</jats:p>")
    article["container-title"] = ["Nature"]
    monkeypatch.setattr(journals.requests, "get", Mock(return_value=response({"message": article})))
    paper = journals.journal_paper("doi", doi)
    assert paper.journal == "Nature"
    assert paper.abstract == "Test & result"
    assert journals.journal_paper("doi", "10.1038/other") is None


@pytest.mark.parametrize("items", [[], [ARTICLE, ARTICLE], [dict(ARTICLE, type="posted-content")]])
def test_missing_ambiguous_or_non_journal_record(monkeypatch, items):
    monkeypatch.setattr(journals.requests, "get", Mock(return_value=response({"message": {"items": items}})))
    assert journals.journal_paper("pii", PII) is None


def test_pubmed_checks_requested_id_and_doi(monkeypatch):
    request = Mock(side_effect=[
        pubmed_record(DOI), pubmed_record(DOI), response({"message": ARTICLE}),
        response({"message": ARTICLE}), response({"esearchresult": {"idlist": ["36599349"]}}),
        pubmed_record("10.1016/other"),
    ])
    monkeypatch.setattr(journals.requests, "get", request)
    assert journals.journal_paper("pmid", "999") is None
    assert journals.journal_paper("pmid", "36599349").paper_id == DOI
    assert journals.journal_paper("doi", DOI) is None
