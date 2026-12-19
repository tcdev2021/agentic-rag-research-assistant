"""OpenAlex Works search. Docs: https://help.openalex.org/api/llm-quick-reference/"""

from __future__ import annotations

import re

from src.discovery.http import ApiClient, DiscoveryError
from src.discovery.records import Record, deduplicate, normalize_doi, plain_text

HOST = "api.openalex.org"
FIELDS = ("id,doi,title,publication_year,authorships,primary_location,cited_by_count,"
          "open_access,abstract_inverted_index")


def _clean_query(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s\-.'\"]", " ", value).split())[:300]


def _auth(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def build_search_params(topic: str, year_from: int | None = None, year_to: int | None = None,
                        author_id: str | None = None, open_access: bool = False,
                        limit: int = 10) -> dict[str, str]:
    params = {"per_page": str(max(1, min(limit, 10))), "select": FIELDS}
    if _clean_query(topic):
        params["search"] = _clean_query(topic)
    filters = []
    if year_from and year_to:
        if year_from > year_to:
            raise DiscoveryError("The start year is after the end year.")
        filters.append(f"publication_year:{int(year_from)}-{int(year_to)}")
    elif year_from:
        filters.append(f"publication_year:>{int(year_from) - 1}")
    elif year_to:
        filters.append(f"publication_year:<{int(year_to) + 1}")
    if author_id:
        if not re.fullmatch(r"A\d{4,}", author_id):
            raise DiscoveryError("Invalid author identifier.")
        filters.append(f"authorships.author.id:{author_id}")
    if open_access:
        filters.append("is_oa:true")
    if filters:
        params["filter"] = ",".join(filters)
    if "search" not in params and not author_id:
        raise DiscoveryError("Enter a topic or an author.")
    return params


def find_author(client: ApiClient, name: str, api_key: str | None) -> tuple[str, str]:
    """Resolve a name to the best-matching author ID and display name."""
    data = client.get_json(HOST, "/authors", {"search": _clean_query(name), "per_page": "1"},
                           _auth(api_key))
    results = data.get("results") or []
    if not results:
        raise DiscoveryError(f"No author matched '{name[:80]}'.")
    identifier = str(results[0].get("id", "")).rsplit("/", 1)[-1]
    return identifier, str(results[0].get("display_name", ""))


def parse_work(work: dict) -> Record:
    location = work.get("primary_location") or {}
    source = location.get("source") or {}
    access = work.get("open_access") or {}
    status = access.get("oa_status")
    if access.get("is_oa") is True:
        label = f"open access ({status})" if status else "open access"
    else:
        label = "closed" if access.get("is_oa") is False else None
    positions = [(i, word) for word, places in (work.get("abstract_inverted_index") or {}).items()
                 for i in places]
    return Record(
        title=plain_text(work.get("title"), 300) or "Untitled record",
        authors=[a["author"]["display_name"] for a in work.get("authorships") or []
                 if (a.get("author") or {}).get("display_name")][:20],
        venue=source.get("display_name"),
        year=work.get("publication_year"),
        doi=normalize_doi(work.get("doi")),
        citations=work.get("cited_by_count"),
        access=label,
        url=location.get("landing_page_url") or work.get("id"),
        abstract=plain_text(" ".join(word for _, word in sorted(positions))),
        source="OpenAlex",
    )


def search(client: ApiClient, params: dict[str, str], api_key: str | None) -> list[Record]:
    data = client.get_json(HOST, "/works", params, _auth(api_key))
    return deduplicate([parse_work(w) for w in data.get("results") or []])[:10]
