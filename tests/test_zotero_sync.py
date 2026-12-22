"""Known-answer tests for the pure helpers of the Zotero sync (ported from PyPSA_BC)."""

from RESource import zotero_sync


def test_extract_dois_unique_normalised_in_order():
    text = (
        "A, doi:10.1016/J.RSER.2023.113406 | b https://doi.org/10.1088/1748-9326/ac83db. "
        "Again (https://doi.org/10.1016/j.rser.2023.113406), end."
    )
    assert zotero_sync.extract_dois(text) == [
        "10.1016/j.rser.2023.113406",
        "10.1088/1748-9326/ac83db",
    ]


def test_item_dois_reads_doi_url_and_extra():
    data = {"DOI": "", "url": "https://doi.org/10.2139/ssrn.6709811", "extra": "DOI: 10.1234/ABC"}
    assert zotero_sync.item_dois(data) == {"10.2139/ssrn.6709811", "10.1234/abc"}


def test_title_key_ignores_case_and_punctuation():
    assert zotero_sync.title_key("Load-Supplying  Capability: A") == zotero_sync.title_key(
        "load supplying capability a"
    )


def test_csl_to_zotero_maps_fields_and_keeps_doi():
    template = {
        "itemType": "journalArticle",
        "title": "",
        "publicationTitle": "",
        "volume": "",
        "pages": "",
        "date": "",
        "DOI": "",
        "url": "",
        "creators": [],
        "collections": [],
    }
    csl = {
        "title": "T",
        "container-title": "J",
        "volume": "74",
        "page": "518-528",
        "issued": {"date-parts": [[2014, 9]]},
        "author": [{"family": "Ibanez", "given": "E."}],
    }
    item = zotero_sync.csl_to_zotero(csl, template, "10.1/x", "COLL")
    assert (item["title"], item["publicationTitle"], item["date"], item["DOI"]) == (
        "T",
        "J",
        "2014-09",
        "10.1/x",
    )
    assert item["creators"] == [{"creatorType": "author", "lastName": "Ibanez", "firstName": "E."}]
    assert item["collections"] == ["COLL"]


def test_extract_dois_keeps_parentheses_inside_doi():
    text = (
        "See https://doi.org/10.1061/(ASCE)WR.1943-5452.0001343. "
        "Also (doi:10.1061/(ASCE)WR.1943-5452.0001343) and (https://doi.org/10.1002/qj.3803)."
    )
    assert zotero_sync.extract_dois(text) == [
        "10.1061/(asce)wr.1943-5452.0001343",
        "10.1002/qj.3803",
    ]
