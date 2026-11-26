import pytest
import requests

from portfolio_intel.market_data.http_fetch import (
    SourceAccessDeniedError,
    SourceUnavailableError,
    fetch_bytes,
)
from tests.fakes import FakeHttpClient, FakeResponse

URL = "https://example.test/file.csv"


def test_successful_response_returns_body() -> None:
    client = FakeHttpClient({URL: [FakeResponse(200, b"payload")]})

    body = fetch_bytes(client, URL, backoff_seconds=0)

    assert body == b"payload"


def test_not_found_returns_none_as_documented_absence() -> None:
    client = FakeHttpClient({URL: [FakeResponse(404)]})

    body = fetch_bytes(client, URL, backoff_seconds=0)

    assert body is None


@pytest.mark.parametrize("status_code", [401, 403])
def test_access_denied_is_not_retried(status_code: int) -> None:
    client = FakeHttpClient({URL: [FakeResponse(status_code)]})

    with pytest.raises(SourceAccessDeniedError):
        fetch_bytes(client, URL, backoff_seconds=0)

    assert client.requested_urls == [URL]


def test_transient_error_is_retried_until_success() -> None:
    client = FakeHttpClient(
        {URL: [FakeResponse(503), requests.ConnectionError(), FakeResponse(200, b"ok")]}
    )

    body = fetch_bytes(client, URL, max_attempts=3, backoff_seconds=0)

    assert body == b"ok"
    assert len(client.requested_urls) == 3


def test_persistent_network_failure_raises_after_bounded_attempts() -> None:
    client = FakeHttpClient({URL: [requests.Timeout(), requests.Timeout()]})

    with pytest.raises(SourceUnavailableError, match="Gave up after 2 attempts"):
        fetch_bytes(client, URL, max_attempts=2, backoff_seconds=0)


def test_unexpected_status_raises_without_retry() -> None:
    client = FakeHttpClient({URL: [FakeResponse(418)]})

    with pytest.raises(SourceUnavailableError, match="Unexpected HTTP 418"):
        fetch_bytes(client, URL, backoff_seconds=0)

    assert client.requested_urls == [URL]
