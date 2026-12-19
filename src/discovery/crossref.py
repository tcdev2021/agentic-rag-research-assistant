"""Crossref DOI metadata. Docs: https://www.crossref.org/documentation/retrieve-metadata/rest-api/"""

from __future__ import annotations

from urllib.parse import quote

from src.discovery.http import ApiClient, DiscoveryError
from src.discovery.records import Record, normalize_doi, plain_text

HOST = "api.crossref.org"


def lookup_doi(client: ApiClient, value: str, mailto: str | None = None) -> Record:
    doi = normalize_doi(value)
    if not doi or any(part in (".", "..") for part in doi.split("/")):
        raise DiscoveryError("That is not a valid DOI. A DOI starts with '10.'.")
    params = {"mailto": mailto} if mailto else {}
    message = client.get_json(HOST, f"/works/{quote(doi, safe='')}", params).get("message") or {}
    parts = (message.get("issued") or {}).get("date-parts") or [[None]]
    authors = [" ".join(filter(None, (a.get("given"), a.get("family")))) or a.get("name", "")
               for a in message.get("author") or []]
    return Record(
        title=plain_text((message.get("title") or ["Untitled record"])[0], 300),
        authors=[a for a in authors if a][:20],
        venue=(message.get("container-title") or [None])[0],
        year=parts[0][0] if parts and parts[0] else None,
        doi=doi,
        citations=message.get("is-referenced-by-count"),
        access=None,  # Crossref does not state open-access status
        url=message.get("URL"),
        abstract=plain_text(message.get("abstract")),
        source="Crossref",
    )
