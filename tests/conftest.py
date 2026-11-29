import os

import pytest


@pytest.fixture(autouse=True)
def isolate_non_live_environment(monkeypatch, request):
    """Local provider configuration must never turn ordinary tests into live API calls."""
    if request.node.get_closest_marker("live") is None:
        for key in list(os.environ):
            if key.startswith("EA_"):
                monkeypatch.delenv(key)
