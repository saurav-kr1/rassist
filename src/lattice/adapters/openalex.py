import logging

import httpx
from pydantic import ValidationError

from lattice.config import get_settings
from lattice.errors import SourceUnavailable
from lattice.models import Paper, SourceName

logger = logging.getLogger(__name__)

BASE_URL = "https://api.openalex.org"
FIELDS = "id,display_name,publication_year,doi,authorships,primary_location"


def search_openalex(query: str, limit: int = 10) -> list[Paper]:
    key = get_settings().openalex_api_key
    if key is None or not key.get_secret_value():
        raise SourceUnavailable("OpenAlex needs OPENALEX_API_KEY in .env")

    params = {"search": query, "per_page": limit, "select": FIELDS}
    headers = {"Authorization": f"Bearer {key.get_secret_value()}"}
    logger.debug("OpenAlex search %r, limit %d", query, limit)

    try:
        response = httpx.get(f"{BASE_URL}/works", params=params, headers=headers, timeout=20)
    except httpx.HTTPError as error:
        raise SourceUnavailable(f"Could not reach OpenAlex: {error}") from error

    if response.status_code != 200:
        raise SourceUnavailable(f"OpenAlex returned HTTP {response.status_code}")

    data = response.json()
    logger.debug("OpenAlex has %s matching works", data["meta"]["count"])

    papers = []
    for work in data["results"]:
        try:
            papers.append(work_to_paper(work))
        except ValidationError as error:
            logger.warning("Skipping OpenAlex work %s: %s", work.get("id"), error)
    return papers


def work_to_paper(work: dict) -> Paper:
    authors = [a["author"]["display_name"] for a in work.get("authorships", []) if a.get("author")]
    location = work.get("primary_location") or {}
    return Paper(
        key=work["id"].rsplit("/", 1)[-1],   # "https://openalex.org/W123" -> "W123"
        title=work.get("display_name"),
        authors=authors,
        year=work.get("publication_year"),
        doi=work.get("doi"),
        url=location.get("landing_page_url"),
        source=SourceName.OPENALEX,
    )