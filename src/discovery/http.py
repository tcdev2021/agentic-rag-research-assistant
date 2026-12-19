"""HTTPS access restricted to two fixed API hosts, with limited backoff."""

from __future__ import annotations

import time
from collections.abc import Callable

import httpx

ALLOWED_HOSTS = frozenset({"api.openalex.org", "api.crossref.org"})


class DiscoveryError(RuntimeError):
    """A lookup failed. The message is safe to show to the user."""


class ApiClient:
    def __init__(self, transport: httpx.BaseTransport | None = None, retries: int = 2,
                 sleep: Callable[[float], None] = time.sleep,
                 charge: Callable[[], None] = lambda: None) -> None:
        self._client = httpx.Client(
            timeout=15.0, follow_redirects=False, transport=transport,
            headers={"User-Agent": "Citeluma/0.1"},
        )
        self._retries, self._sleep, self._charge = retries, sleep, charge

    def __enter__(self) -> ApiClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self._client.close()

    def get_json(self, host: str, path: str, params: dict[str, str],
                 headers: dict[str, str] | None = None) -> dict:
        """GET a JSON document from an allowed host. ``path`` must already be URL encoded."""
        if host not in ALLOWED_HOSTS or not path.startswith("/") or ".." in path:
            raise DiscoveryError("That destination is not allowed.")
        url = f"https://{host}{path}"
        for attempt in range(self._retries + 1):
            self._charge()
            try:
                response = self._client.get(url, params=params, headers=headers)
            except httpx.TimeoutException:
                if attempt < self._retries:
                    self._sleep(2.0**attempt)
                    continue
                raise DiscoveryError(f"{host} timed out. Try again later.") from None
            except httpx.HTTPError:
                raise DiscoveryError(f"Could not connect to {host}.") from None
            status = response.status_code
            if status == 429 or status >= 500:
                wait = _retry_after(response, 2.0**attempt)
                if attempt < self._retries and wait <= 8:
                    self._sleep(wait)
                    continue
                reason = "rate limit reached" if status == 429 else "service error"
                raise DiscoveryError(f"{host}: {reason} (HTTP {status}). Try again later.")
            if status == 404:
                raise DiscoveryError("No record was found.")
            if status in (401, 403):
                raise DiscoveryError(f"{host} rejected the request. Check the configured key.")
            if status != 200:
                raise DiscoveryError(f"{host} returned HTTP {status}.")
            if len(response.content) > 5_000_000:
                raise DiscoveryError(f"{host} returned an unexpectedly large response.")
            try:
                data = response.json()
            except ValueError:
                data = None
            if not isinstance(data, dict):
                raise DiscoveryError(f"{host} returned an unreadable response.")
            return data
        raise DiscoveryError("The request failed.")


def _retry_after(response: httpx.Response, default: float) -> float:
    try:
        return max(0.0, float(response.headers.get("retry-after", default)))
    except ValueError:
        return default
