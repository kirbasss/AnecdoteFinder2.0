from ml.recommendation.diversity import diversify_hits
from ml.retrieval import SearchHit
from ml.vectors import as_float_vector


def test_mmr_delays_similar_jokes_without_removing_them() -> None:
    hits = [SearchHit(joke_id=i, rank=i, score=1 / i) for i in range(1, 4)]
    vectors = [as_float_vector(row) for row in ([1, 0], [1, 0], [0, 1])]
    result = diversify_hits(hits, vectors=vectors, previous=[], limit=10)
    assert result == [hits[0], hits[2], hits[1]]
    assert diversify_hits(hits, vectors=vectors, previous=[], limit=3, penalty=0) == hits


def test_previous_page_changes_first_pick_but_does_not_impose_a_quota() -> None:
    hits = [SearchHit(joke_id=i, rank=i, score=1 / i) for i in range(1, 4)]
    same = as_float_vector([1, 0])
    different = as_float_vector([0, 1])
    result = diversify_hits(hits, vectors=[same, different, same], previous=[same], limit=2)
    assert result == [hits[1], hits[0]]
    assert diversify_hits(hits, vectors=[same] * 3, previous=[same], limit=3) == hits
    assert diversify_hits([], vectors=[], previous=[same], limit=10) == []
