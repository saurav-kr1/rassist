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
        "landing_page_url": "https://example.org/p"
    },
}


def test_work_to_paper():
    paper = work_to_paper(SAMPLE)

    assert paper.key == "W123"
    assert paper.authors == ["A. Rao", "B. Sen"]
    assert paper.doi == "10.1/xyz"
    assert paper.source is SourceName.OPENALEX


def test_missing_location_gives_no_url():
    paper = work_to_paper({
        **SAMPLE,
        "primary_location": None
    })

    assert paper.url is None