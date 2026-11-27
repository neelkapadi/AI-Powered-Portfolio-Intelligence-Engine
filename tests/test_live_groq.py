"""Live check of the Groq client. Opt-in: ``pytest -m integration``.

Needs ``GROQ_API_KEY``; without it the test is skipped, which is not a pass.
"""

import os

import pytest
import requests

from portfolio_intel.insights.language_model import groq_client_from_environment

pytestmark = pytest.mark.integration


def test_groq_answers_a_short_prompt() -> None:
    with requests.Session() as session:
        client = groq_client_from_environment(os.environ, session)
        if client is None:
            pytest.skip("GROQ_API_KEY is not set")

        answer = client.complete(
            system="Reply with exactly the word the user gives, nothing else.",
            user="portfolio",
        )

    assert "portfolio" in answer.lower()
