from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class SourceName(StrEnum):
    ZOTERO = "zotero"
    SCOPUS = "scopus"
    OPENALEX = "openalex"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    ARXIV = "arxiv"
    WEB = "web"


class Paper(BaseModel):
    key: str                                   # our id for this paper
    title: str = Field(min_length=1)
    authors: list[str] = []
    year: int | None = Field(default=None, ge=1800, le=2100)
    doi: str | None = None
    abstract: str | None = None
    source: SourceName
    url: str | None = None
    venue: str | None = None                   # journal or conference name
    in_library: bool = False

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("title must not be blank")
        return value

    @field_validator("doi")
    @classmethod
    def clean_doi(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().lower()
        for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
            if value.startswith(prefix):
                value = value[len(prefix):]
        return value or None

    def short_citation(self) -> str:
        """Return a short in-text citation such as "Rao et al. (2022)"."""
        year = self.year if self.year is not None else "n.d."
        if not self.authors:
            return f"Unknown ({year})"
        surname = self.authors[0].split()[-1]
        if len(self.authors) == 1:
            return f"{surname} ({year})"
        if len(self.authors) == 2:
            return f"{surname} & {self.authors[1].split()[-1]} ({year})"
        return f"{surname} et al. ({year})"
