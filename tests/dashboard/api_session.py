"""Use the API's test client where the dashboard expects an HTTP session."""

from collections.abc import Mapping
from dataclasses import dataclass

import httpx2
from fastapi.testclient import TestClient


@dataclass
class InProcessSession:
    """Starlette's test client rejects timeouts, which real sessions need."""

    client: TestClient

    def get(self, url: str, *, timeout: float) -> httpx2.Response:
        return self.client.get(url)

    def post(
        self,
        url: str,
        *,
        timeout: float,
        json: object = None,
        files: Mapping[str, tuple[str, bytes, str]] | None = None,
    ) -> httpx2.Response:
        return self.client.post(url, json=json, files=files)
