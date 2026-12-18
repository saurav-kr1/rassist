import logging

from pydantic import ValidationError

from lattice.config import get_settings
from lattice.errors import (
    HTTPFailure,
    SourceUnavailable
)
from lattice.models import Paper, SourceName
from lattice.net.cache import get_cache
from lattice.net.client import BaseClient

logger = logging.getLogger(__name__)

BASE_URL = "https://api.openalex.org"

FIELDS = (
    "id,display_name,publication_year,"
    "doi,authorships,primary_location"
)


def make_client() -> BaseClient:
    settings = get_settings()
    key = settings.openalex_api_key

    if key is None or not key.get_secret_value():
        raise SourceUnavailable(
            "OpenAlex needs OPENALEX_API_KEY in .env"
        )

    return BaseClient(
        BASE_URL,
        headers={
            "Authorization":
            f"Bearer {key.get_secret_value()}"
        },
        cache=get_cache(),
        ttl_seconds=settings.cache_ttl_hours * 3600
    )


def search_openalex(
    query: str,
    limit: int = 10,
    *,
    year_from: int | None = None,
    use_cache: bool = True
) -> list[Paper]:

    params = {
        "search": query,
        "per_page": limit,
        "select": FIELDS
    }

    if year_from is not None:
        # OpenAlex filter syntax: only works published on or after 1 Jan of that year
        params["filter"] = f"from_publication_date:{year_from}-01-01"

    logger.debug(
        "OpenAlex search %r, limit %d",
        query,
        limit
    )

    try:
        with make_client() as client:
            data = client.get_json(
                "/works",
                params,
                use_cache=use_cache
            )

    except HTTPFailure as error:
        hint = (
            " (check OPENALEX_API_KEY)"
            if error.status in (401, 403)
            else ""
        )

        raise SourceUnavailable(
            f"OpenAlex failed: {error}{hint}"
        ) from error

    logger.debug(
        "OpenAlex has %s matching works",
        data["meta"]["count"]
    )

    papers = []

    for work in data["results"]:
        try:
            papers.append(work_to_paper(work))

        except ValidationError as error:
            logger.warning(
                "Skipping OpenAlex work %s: %s",
                work.get("id"),
                error
            )

    return papers


def work_to_paper(work: dict) -> Paper:
    authors = [a["author"]["display_name"] for a in work.get("authorships", []) if a.get("author")]
    location = work.get("primary_location") or {}
    venue = (location.get("source") or {}).get("display_name")
    return Paper(
        key=work["id"].rsplit("/", 1)[-1],   # "https://openalex.org/W123" -> "W123"
        title=work.get("display_name"),
        authors=authors,
        year=work.get("publication_year"),
        doi=work.get("doi"),
        url=location.get("landing_page_url"),
        venue=venue,
        source=SourceName.OPENALEX,
    )
