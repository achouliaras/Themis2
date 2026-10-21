"""Shared fixtures: a few kept train layouts (default layout filters), selected once per session."""
import pytest

from semantic_prefs.env import LayoutSelector


@pytest.fixture(scope="session")
def layouts():
    selector = LayoutSelector()
    return [selector.take("train", i, (0,)) for i in range(6)]
