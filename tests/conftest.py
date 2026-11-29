import pytest

import src.config as config


@pytest.fixture(autouse=True)
def fast_tool_timeout(monkeypatch):
    # The simulated slow downstream sleeps 3x this budget, so keep it tiny:
    # the timeout path stays real but the suite stays fast.
    monkeypatch.setattr(config, "TOOL_TIMEOUT_SECONDS", 0.05)
