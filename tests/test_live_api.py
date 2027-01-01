import os

import pytest
from fastapi.testclient import TestClient

from ma_rank_v2.api import app
from ma_rank_v2.llm_graphrag import expected_claims

pytestmark = pytest.mark.skipif(
    os.getenv("MA_RANK_LIVE_TESTS") != "1",
    reason="Requires a populated live Neo4j database.",
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["synthetic"] is True


def test_live_health(client):
    response = client.get("/health")
    data = response.json()

    assert response.status_code == 200
    assert data["status"] == "healthy"
    assert data["neo4j"] == "connected"
    assert data["cached_resumes"] == 12000
    assert data["cached_jobs"] == 6000
    assert data["embedding_dimensions"] == 32


def test_job_pagination(client):
    response = client.get("/api/v2/jobs?offset=10&limit=5")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 6000
    assert len(data["jobs"]) == 5
    assert data["offset"] == 10


def test_job_details(client):
    response = client.get("/api/v2/jobs/JOB-000001")

    assert response.status_code == 200

    data = response.json()

    assert data["title"] == "Data Engineering"
    assert data["required"]["Python"] == 24


def test_unknown_job(client):
    response = client.get("/api/v2/jobs/JOB-999999")

    assert response.status_code == 404


def test_cached_ranking(client):
    response = client.post(
        "/api/v2/rank",
        json={
            "job_id": "JOB-000001",
            "mode": "cached",
            "top_k": 3,
            "explanation": "none",
        },
    )

    assert response.status_code == 200

    ranking = response.json()["ranking"]["top_results"]

    assert len(ranking) == 3
    assert len({item["resume_id"] for item in ranking}) == 3
    assert all(
        item["all_requirements_met"] for item in ranking
    )


def test_native_vector_ranking(client):
    response = client.post(
        "/api/v2/rank",
        json={
            "job_id": "JOB-000001",
            "mode": "native",
            "top_k": 3,
            "explanation": "none",
        },
    )

    assert response.status_code == 200

    ranking = response.json()["ranking"]

    assert ranking["vector_candidates"] > 0
    assert ranking["graph_candidates"] > 0
    assert len(ranking["top_results"]) == 3


def test_live_verified_workflow(client):
    response = client.post(
        "/api/v2/rank",
        json={
            "job_id": "JOB-000001",
            "top_k": 3,
            "explanation": "verified",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["verified_candidates"] == 3
    assert data["verified_citations"] == 18

    assert data["agent_trace"] == [
        "job_analysis",
        "retrieval",
        "evidence_retrieval",
        "verification",
        "explanation",
    ]


def test_live_graph_integrity(client):
    with app.state.driver.session(database="neo4j") as session:
        record = session.run("""
            MATCH (e:Evidence)
            WHERE NOT (e)<-[:HAS_EVIDENCE]-(:Resume)
               OR NOT (e)-[:MENTIONS]->(:Skill)
            RETURN count(e) AS invalid
        """).single(strict=True)

        assert record["invalid"] == 0


def test_live_vector_index(client):
    with app.state.driver.session(database="neo4j") as session:
        record = session.run("""
            SHOW VECTOR INDEXES
            YIELD name, state
            WHERE name = 'resume_embedding_v2'
            RETURN state
        """).single(strict=True)

        assert record["state"] == "ONLINE"


@pytest.mark.parametrize(
    "body",
    [
        {"job_id": "invalid"},
        {"job_id": "JOB-000001", "top_k": 0},
        {"job_id": "JOB-000001", "top_k": 21},
        {"job_id": "JOB-000001", "mode": "unsupported"},
        {"job_id": "JOB-000001", "explanation": "unsupported"},
        {"job_id": "JOB-000001", "resume_data": "unapproved"},
        {"job_id": "JOB-000001", "explanation": "llm", "top_k": 4},
    ],
)
def test_invalid_request(client, body):
    response = client.post("/api/v2/rank", json=body)
    assert response.status_code == 422


def test_unknown_ranking_job(client):
    response = client.post(
        "/api/v2/rank",
        json={"job_id": "JOB-999999"},
    )

    assert response.status_code == 404


def test_benchmark_endpoint(client):
    response = client.get("/api/v2/benchmark")

    assert response.status_code == 200

    data = response.json()

    assert data["synthetic"] is True
    assert data["split"] == "test"
    assert data["queries_evaluated"] == 914


def test_llm_verified_api_response(client, monkeypatch):
    def mock_llm(candidate, model):
        return {
            "output": {
                "resume_id": candidate["resume_id"],
                "claims": [
                    {
                        key: value
                        for key, value in claim.items()
                        if key != "source_text"
                    }
                    for claim in expected_claims(candidate).values()
                ],
            },
            "latency_ms": 1.0,
        }

    monkeypatch.setattr(
        "ma_rank_v2.llm_graphrag.call_ollama",
        mock_llm,
    )

    response = client.post(
        "/api/v2/rank",
        json={
            "job_id": "JOB-000001",
            "explanation": "llm",
            "top_k": 1,
        },
    )

    assert response.status_code == 200

    explanation = response.json()["explanations"][0]

    assert explanation["model_status"] == "verified"
    assert explanation["model_claims_verified"] == 6


def test_llm_api_fallback(client, monkeypatch):
    def invalid_llm(candidate, model):
        return {
            "output": {
                "resume_id": "RES-999999",
                "claims": [],
            },
            "latency_ms": 1.0,
        }

    monkeypatch.setattr(
        "ma_rank_v2.llm_graphrag.call_ollama",
        invalid_llm,
    )

    response = client.post(
        "/api/v2/rank",
        json={
            "job_id": "JOB-000001",
            "explanation": "llm",
            "top_k": 1,
        },
    )

    assert response.status_code == 200

    explanation = response.json()["explanations"][0]

    assert explanation["model_status"] == "fallback"
    assert explanation["generation_mode"] == "deterministic_grounded"
    assert explanation["model_claims_verified"] == 0


def test_dashboard_endpoint(client):
    response = client.get("/dashboard")

    assert response.status_code == 200
    assert "MA-Rank" in response.text
    assert "Run experiment" in response.text
