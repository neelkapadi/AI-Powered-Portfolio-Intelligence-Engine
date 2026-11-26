"""Bounded, retrying HTTP downloads for public market data files."""

import logging
import time
from pathlib import Path
from typing import Protocol

import requests

logger = logging.getLogger(__name__)

TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
ACCESS_DENIED_STATUS_CODES = frozenset({401, 403})


class HttpResponse(Protocol):
    """The part of an HTTP response this module relies on."""

    @property
    def status_code(self) -> int: ...

    @property
    def content(self) -> bytes: ...


class HttpClient(Protocol):
    """Anything with a requests-style ``get``, such as ``requests.Session``."""

    def get(self, url: str, *, timeout: float) -> HttpResponse: ...


class SourceUnavailableError(RuntimeError):
    """The source kept failing or returned an unexpected response."""


class SourceAccessDeniedError(RuntimeError):
    """The source refused the request, so retrying cannot help."""


def fetch_bytes(
    client: HttpClient,
    url: str,
    *,
    timeout_seconds: float = 30.0,
    max_attempts: int = 3,
    backoff_seconds: float = 2.0,
) -> bytes | None:
    """Download a URL and return its body, or None when the source has no such file.

    A 404 response is treated as documented absence (for example, no bhavcopy on
    an exchange holiday). Network errors and throttling are retried with a
    growing pause.

    Raises:
        SourceAccessDeniedError: The source answered 401 or 403.
        SourceUnavailableError: Retries were exhausted or the status was unexpected.
    """
    for attempt in range(1, max_attempts + 1):
        # Network-level failures are transient; anything else is a real error.
        try:
            response = client.get(url, timeout=timeout_seconds)
        except (requests.ConnectionError, requests.Timeout) as exc:
            failure = f"network error: {type(exc).__name__}"
        else:
            if response.status_code == 200:
                return response.content
            if response.status_code == 404:
                return None
            if response.status_code in ACCESS_DENIED_STATUS_CODES:
                raise SourceAccessDeniedError(
                    f"Access denied (HTTP {response.status_code}) for {url}"
                )
            if response.status_code not in TRANSIENT_STATUS_CODES:
                raise SourceUnavailableError(
                    f"Unexpected HTTP {response.status_code} for {url}"
                )
            failure = f"HTTP {response.status_code}"

        logger.warning(
            "Attempt %d/%d failed for %s (%s)", attempt, max_attempts, url, failure
        )
        # Back off longer after each failure so throttling can clear.
        if attempt < max_attempts:
            time.sleep(backoff_seconds * attempt)

    raise SourceUnavailableError(f"Gave up after {max_attempts} attempts for {url}")


def save_download(target_path: Path, body: bytes) -> None:
    """Write a downloaded file so an interrupted run never leaves a partial copy.

    The body goes to a temporary name first and is renamed into place, so a
    file at ``target_path`` is always complete.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = target_path.with_name(target_path.name + ".partial")
    partial_path.write_bytes(body)
    partial_path.replace(target_path)
