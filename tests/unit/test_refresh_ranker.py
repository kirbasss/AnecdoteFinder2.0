from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from bot import dependencies
from db.models import InteractionEventType
from ml.inference.recommendation import active_ranker_path
from ml.recommendation.feedback import FeedbackLabel
from training.refresh_ranker import (
    changed_count,
    should_promote,
    snapshot,
    split_for_validation,
    write_json,
)


def test_holdout_does_not_reuse_previously_evaluated_votes() -> None:
    now = datetime.now(UTC)
    labels = [
        FeedbackLabel(1, i, InteractionEventType.LIKE, now + timedelta(minutes=i))
        for i in range(100)
    ]
    history, future = split_for_validation(labels, snapshot(labels[:90]))
    assert len(history) == 90
    assert len(future) == 10
    assert {row.joke_id for row in future} == set(range(90, 100))
    assert split_for_validation(labels, snapshot(labels)) == (labels, [])


def test_changed_votes_include_corrections_and_undo() -> None:
    now = datetime.now(UTC)
    vote = FeedbackLabel(1, 42, InteractionEventType.LIKE, now)
    changed = FeedbackLabel(1, 42, InteractionEventType.DISLIKE, now)
    previous = snapshot([vote])
    assert changed_count(previous, snapshot([vote])) == 0
    assert changed_count(previous, snapshot([changed])) == 1
    assert changed_count(previous, {}) == 1
    assert changed_count({}, previous) == 1


def test_candidate_needs_to_beat_profile_and_incumbent() -> None:
    assert not should_promote({})
    for score in (0.0, 0.4, 0.5):
        assert not should_promote(dict(candidate=score, profile=0.5, incumbent=0.4))
    assert not should_promote(dict(candidate=0.6, profile=0.3, incumbent=0.6))
    assert should_promote(dict(candidate=0.7, profile=0.5, incumbent=0.6))


def test_reload_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original, updated = Mock(), Mock()
    loader = Mock(side_effect=[original, updated, ValueError("bad artifact"), original])
    monkeypatch.setattr(dependencies, "load_checked_ranker", loader)
    cache = dependencies._RankerCache()
    pointer = tmp_path / "active.json"
    assert cache.get(tmp_path) is original
    write_json(pointer, {"version": "123-1"})
    assert cache.get(tmp_path) is updated
    assert cache.get(tmp_path) is updated
    assert loader.call_count == 2
    write_json(pointer, {"version": "123-2"})
    assert cache.get(tmp_path) is updated
    pointer.unlink()
    assert cache.get(tmp_path) is original
    write_json(pointer, {"version": "../other"})
    with pytest.raises(ValueError, match="Invalid ranker version"):
        active_ranker_path(tmp_path)
