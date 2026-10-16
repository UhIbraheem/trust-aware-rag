import pytest

from tarag.store import Hit


@pytest.fixture
def hits():
    """Two placeholder passages. Content is deliberately generic, not taken from any paper."""
    return [
        Hit(chunk_id="P01-000", paper_id="P01", title="Fixture Paper A", year="2025", section="Intro",
            text="The widget sorter uses three bins.", score=0.9),
        Hit(chunk_id="P02-004", paper_id="P02", title="Fixture Paper B", year="2025", section="Method",
            text="The widget sorter uses five bins.", score=0.8),
    ]
