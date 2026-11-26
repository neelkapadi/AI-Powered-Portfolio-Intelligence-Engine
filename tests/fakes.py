"""Small fakes for the external boundaries used in tests."""

import io
import zipfile
from dataclasses import dataclass, field

import requests


@dataclass
class FakeResponse:
    status_code: int
    content: bytes = b""


@dataclass
class FakeHttpClient:
    """Replays scripted responses per URL and records every request."""

    responses: dict[str, list[FakeResponse | requests.RequestException]]
    requested_urls: list[str] = field(default_factory=list[str])

    def get(self, url: str, *, timeout: float) -> FakeResponse:
        self.requested_urls.append(url)
        outcome = self.responses[url].pop(0)
        if isinstance(outcome, requests.RequestException):
            raise outcome
        return outcome


def make_zip(csv_text: str) -> bytes:
    """Build an NSE-style zip holding one CSV file."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("bhavcopy.csv", csv_text)
    return buffer.getvalue()
