import numpy as np
import pytest

from ma_rank_v2.graph_embeddings import (
    build_adjacency,
    graph_embeddings,
    normalize_rows,
    pool_embedding,
)
from ma_rank_v2.graph_ingestion import batches, dataset_fingerprint
from ma_rank_v2.graph_ranking import cosine_score, score_candidate
from ma_rank_v2.vector_retrieval import exact_search, validate_vector


def test_symmetric_adjacency():
    matrix = build_adjacency(
        ["Python", "SQL"],
        [("Python", "SQL", 5)],
    )

    np.testing.assert_array_equal(matrix, [[0, 5], [5, 0]])


def test_multiple_edge_weights():
    matrix = build_adjacency(
        ["A", "B"],
        [("A", "B", 2), ("A", "B", 3)],
    )

    assert matrix[0, 1] == 5
    assert matrix[1, 0] == 5


def test_empty_adjacency():
    matrix = build_adjacency(["A", "B"], [])
    assert np.count_nonzero(matrix) == 0


def test_duplicate_skill_rejection():
    with pytest.raises(ValueError):
        build_adjacency(["A", "A"], [])


@pytest.mark.parametrize(
    "edge",
    [
        ("A", "C", 1),
        ("A", "A", 1),
        ("A", "B", 0),
        ("A", "B", -1),
        ("A", "B", float("nan")),
        ("A", "B", float("inf")),
    ],
)
def test_invalid_graph_edges(edge):
    with pytest.raises(ValueError):
        build_adjacency(["A", "B"], [edge])


def test_embedding_dimensions():
    matrix = np.array([
        [0, 3, 1],
        [3, 0, 2],
        [1, 2, 0],
    ])

    embeddings = graph_embeddings(matrix, dimensions=2)

    assert embeddings.shape == (3, 2)
    assert np.isfinite(embeddings).all()


def test_embedding_normalization():
    matrix = np.array([
        [0, 3, 1],
        [3, 0, 2],
        [1, 2, 0],
    ])

    embeddings = graph_embeddings(matrix, dimensions=3)

    np.testing.assert_allclose(
        np.linalg.norm(embeddings, axis=1),
        np.ones(3),
    )


def test_embedding_reproducibility():
    matrix = np.array([[0, 3], [3, 0]])

    first = graph_embeddings(matrix, dimensions=2)
    second = graph_embeddings(matrix, dimensions=2)

    np.testing.assert_allclose(first, second)


def test_isolated_skill_embeddings():
    vectors = graph_embeddings(
        np.zeros((3, 3)),
        dimensions=3,
    )

    assert np.isfinite(vectors).all()

    np.testing.assert_allclose(
        np.linalg.norm(vectors, axis=1),
        np.ones(3),
    )


@pytest.mark.parametrize(
    "matrix,dimensions,steps",
    [
        ([[0, 1, 2], [1, 0, 2]], 2, 3),
        ([[0, 1], [1, 0]], 0, 3),
        ([[0, 1], [1, 0]], 3, 3),
        ([[0, 1], [1, 0]], 2, 0),
        ([[0, -1], [-1, 0]], 2, 3),
        ([[0, 1], [2, 0]], 2, 3),
        ([[0, float("nan")], [float("nan"), 0]], 2, 3),
    ],
)
def test_invalid_embedding_inputs(matrix, dimensions, steps):
    with pytest.raises(ValueError):
        graph_embeddings(matrix, dimensions, steps)


def test_zero_row_normalization():
    result = normalize_rows([[0, 0], [3, 4]])

    np.testing.assert_allclose(
        result,
        [[0, 0], [0.6, 0.8]],
    )


def test_weighted_embedding_pooling():
    result = pool_embedding(
        [("A", 3), ("B", 4)],
        {"A": 0, "B": 1},
        np.eye(2),
    )

    np.testing.assert_allclose(result, [0.6, 0.8])


def test_empty_embedding_pool():
    result = pool_embedding(
        [],
        {"A": 0},
        np.array([[1.0, 0.0]]),
    )

    assert result is None


def test_zero_weight_pool():
    assert pool_embedding(
        [("A", 0)],
        {"A": 0},
        np.array([[1.0, 0.0]]),
    ) is None


@pytest.mark.parametrize(
    "items",
    [
        [("Unknown", 1)],
        [("A", -1)],
        [("A", float("nan"))],
        [("A", float("inf"))],
    ],
)
def test_invalid_pooling(items):
    with pytest.raises(ValueError):
        pool_embedding(items, {"A": 0}, np.eye(2))


def test_vector_normalization():
    np.testing.assert_allclose(
        validate_vector([3, 4], dimensions=2),
        [0.6, 0.8],
    )


@pytest.mark.parametrize(
    "vector",
    [
        [0, 0],
        [1, 2, 3],
        [float("nan"), 1],
        [float("inf"), 1],
        [[1, 2]],
    ],
)
def test_invalid_search_vectors(vector):
    with pytest.raises(ValueError):
        validate_vector(vector, dimensions=2)


def test_exact_retrieval_order():
    matrix = np.array([
        [1, 0],
        [0, 1],
        [-1, 0],
    ])

    result = exact_search(
        ["A", "B", "C"],
        matrix,
        [1, 0],
        3,
    )

    assert result == ["A", "B", "C"]


def test_exact_search_limit():
    assert exact_search(
        ["A", "B", "C"],
        np.eye(3),
        [0, 1, 0],
        1,
    ) == ["B"]


def evidence(skill, months, status="demonstrated"):
    return {
        "skill": skill,
        "months": months,
        "status": status,
        "evidence_id": f"E-{skill}-{months}",
    }


def test_fully_qualified_candidate():
    result = score_candidate(
        {"Python": 12},
        ["SQL"],
        [evidence("Python", 24), evidence("SQL", 18)],
        1.0,
    )

    assert result["score"] == 1.0
    assert result["all_requirements_met"]


def test_insufficient_experience():
    result = score_candidate(
        {"Python": 12},
        [],
        [evidence("Python", 6)],
        1.0,
    )

    assert result["required_coverage"] == 0.0
    assert result["experience_attainment"] == 0.5
    assert not result["all_requirements_met"]


@pytest.mark.parametrize("status", ["negated", "learning"])
def test_unsupported_skill_experience(status):
    result = score_candidate(
        {"Python": 12},
        [],
        [evidence("Python", 24, status)],
        1.0,
    )

    assert result["required_coverage"] == 0
    assert not result["all_requirements_met"]


def test_duplicate_evidence_uses_longest_duration():
    result = score_candidate(
        {"Python": 12},
        [],
        [evidence("Python", 6), evidence("Python", 24)],
        0.5,
    )

    assert result["matched_requirements"][0]["actual_months"] == 24


def test_preferred_skill_partial_coverage():
    result = score_candidate(
        {"Python": 12},
        ["SQL", "Docker"],
        [evidence("Python", 12), evidence("SQL", 12)],
        0.5,
    )

    assert result["preferred_coverage"] == 0.5


def test_missing_required_skill():
    result = score_candidate(
        {"Python": 12, "SQL": 12},
        [],
        [evidence("Python", 12)],
        0.5,
    )

    assert result["required_coverage"] == 0.5
    assert result["missing_requirements"][0]["skill"] == "SQL"


def test_ranking_evidence_reference():
    result = score_candidate(
        {"Python": 12},
        [],
        [evidence("Python", 24)],
        0.5,
    )

    assert result["matched_requirements"][0]["evidence_id"] == (
        "E-Python-24"
    )


def test_exact_experience_threshold():
    result = score_candidate(
        {"Python": 12},
        [],
        [evidence("Python", 12)],
        0.5,
    )

    assert result["all_requirements_met"]


@pytest.mark.parametrize(
    "required,similarity",
    [
        ({}, 0.5),
        ({"Python": 0}, 0.5),
        ({"Python": -1}, 0.5),
        ({"Python": 12}, -0.1),
        ({"Python": 12}, 1.1),
        ({"Python": 12}, float("nan")),
    ],
)
def test_invalid_ranking_inputs(required, similarity):
    with pytest.raises(ValueError):
        score_candidate(required, [], [], similarity)


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ([1, 0], [1, 0], 1.0),
        ([1, 0], [0, 1], 0.5),
        ([1, 0], [-1, 0], 0.0),
        ([0, 0], [1, 0], 0.0),
    ],
)
def test_cosine_similarity(left, right, expected):
    assert cosine_score(left, right) == pytest.approx(expected)


@pytest.mark.parametrize(
    "left,right",
    [
        ([1, 0], [1, 0, 0]),
        ([[1, 0]], [1, 0]),
        ([float("nan"), 0], [1, 0]),
        ([1, 0], [float("inf"), 0]),
    ],
)
def test_invalid_cosine_inputs(left, right):
    with pytest.raises(ValueError):
        cosine_score(left, right)


def test_batch_partitioning():
    assert list(batches(range(5), 2)) == [
        [0, 1], [2, 3], [4],
    ]


def test_empty_batches():
    assert list(batches([], 3)) == []


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        list(batches([1], 0))


def test_dataset_fingerprint_changes(tmp_path):
    files = [
        "ontology.json",
        "resumes_extracted.jsonl",
        "jobs_extracted.jsonl",
    ]

    for filename in files:
        (tmp_path / filename).write_text("original", encoding="utf-8")

    before = dataset_fingerprint(tmp_path)

    (tmp_path / files[0]).write_text("modified", encoding="utf-8")

    after = dataset_fingerprint(tmp_path)

    assert before != after
