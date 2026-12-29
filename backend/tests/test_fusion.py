"""Rank fusion and scoring."""

import pytest

from app.rag.fusion import reciprocal_rank_fusion
from app.rag.scoring import Label, matches, recall


def test_items_in_both_rankings_win() -> None:
    scores = reciprocal_rank_fusion([[1, 2], [3, 2]], k=60)
    assert max(scores, key=scores.__getitem__) == 2
    assert scores[2] == pytest.approx(2 / 62)


def test_passage_matching_ignores_case_and_line_breaks() -> None:
    label = Label("a.txt", "closes at SIX")
    assert matches(label, "It closes\nat six.", "a.txt")
    assert not matches(label, "It closes at six.", "b.txt")


def test_recall_needs_labels() -> None:
    with pytest.raises(ValueError):
        recall([], [])
