import pytest
from pydantic import ValidationError

from lattice.models import Paper, SourceName


def test_paper_from_messy_dict():
    paper = Paper.model_validate({
        "key": "p1",
        "title": "  Battery thermal management  ",
        "year": 2023,
        "doi": "https://doi.org/10.1000/ABC",
        "source": "openalex",
    })
    assert paper.title == "Battery thermal management"
    assert paper.doi == "10.1000/abc"
    assert paper.source is SourceName.OPENALEX
    assert paper.in_library is False


def test_missing_title_is_rejected():
    with pytest.raises(ValidationError):
        Paper.model_validate({"key": "p2", "source": "zotero"})


def test_blank_title_is_rejected():
    with pytest.raises(ValidationError):
        Paper.model_validate({"key": "p3", "title": "   ", "source": "zotero"})


def test_impossible_year_is_rejected():
    with pytest.raises(ValidationError):
        Paper.model_validate({"key": "p4", "title": "X", "year": 3000, "source": "zotero"})

def make_paper(authors: list[str], year: int | None = 2022) -> Paper:
    return Paper(key="p", title="T", authors=authors, year=year, source=SourceName.ZOTERO)


def test_short_citation_one_and_two_authors():
    assert make_paper(["Asha Rao"]).short_citation() == "Rao (2022)"
    assert make_paper(["Asha Rao", "Bina Sen"]).short_citation() == "Rao & Sen (2022)"


def test_short_citation_many_authors_uses_et_al():
    paper = make_paper(["Asha Rao", "Bina Sen", "Chirag Das"])
    assert paper.short_citation() == "Rao et al. (2022)"


def test_short_citation_without_authors_or_year():
    assert make_paper([], year=None).short_citation() == "Unknown (n.d.)"
