import pytest

from src.readme_tables import README, current, fill, render


def test_readme_tables_match_the_results_files():
    """Fails if a results file changed and `python -m src.readme_tables` was not rerun (or a number was hand-edited)."""
    assert current(README.read_text()) == render()


def test_fill_replaces_only_between_markers():
    text = "intro\n<!-- table:headline -->\nold\n<!-- /table:headline -->\noutro\n"
    out = fill(text, {"headline": "new"})
    assert out == "intro\n<!-- table:headline -->\nnew\n<!-- /table:headline -->\noutro\n"


def test_fill_requires_the_markers():
    with pytest.raises(ValueError):
        fill("no markers here", {"headline": "new"})
