from lattice.adapters.openalex import work_to_paper
from lattice.models import SourceName


SAMPLE = {
    "id": "https://openalex.org/W123",
    "display_name": "Cooling of LFP packs",
    "publication_year": 2022,
    "doi": "https://doi.org/10.1/XYZ",
    "authorships": [
        {"author": {"display_name": "A. Rao"}},
        {"author": {"display_name": "B. Sen"}},
    ],
    "primary_location": {
        "landing_page_url": "https://example.org/p",
        "source": {"display_name": "Journal of Power Sources"},
    },
}


def test_work_to_paper():
    paper = work_to_paper(SAMPLE)

    assert paper.key == "W123"
    assert paper.authors == ["A. Rao", "B. Sen"]
    assert paper.doi == "10.1/xyz"
    assert paper.source is SourceName.OPENALEX
    assert paper.venue == "Journal of Power Sources"


def test_missing_location_gives_no_url():
    paper = work_to_paper({
        **SAMPLE,
        "primary_location": None
    })

    assert paper.url is None
    assert paper.venue is None


def test_year_from_adds_openalex_filter(monkeypatch):
    import httpx

    from lattice.adapters import openalex
    from lattice.net.client import BaseClient

    seen = {}

    def handler(request):
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json={"meta": {"count": 1}, "results": [SAMPLE]})

    def fake_client():
        return BaseClient("https://api.openalex.org", transport=httpx.MockTransport(handler))

    monkeypatch.setattr(openalex, "make_client", fake_client)
    papers = openalex.search_openalex("cooling", 5, year_from=2020)

    assert seen["params"]["filter"] == "from_publication_date:2020-01-01"
    assert [p.key for p in papers] == ["W123"]
