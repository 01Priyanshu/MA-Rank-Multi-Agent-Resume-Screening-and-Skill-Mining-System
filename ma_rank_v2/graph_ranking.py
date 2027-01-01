"""Dual-path graph retrieval and evidence-aware synthetic ranking."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from neo4j import GraphDatabase

from ma_rank_v2.vector_retrieval import vector_search

GRAPH_CANDIDATE_QUERY = """
MATCH (j:Job {id: $job_id})-[req:REQUIRES]->(s:Skill)
MATCH (s)<-[:MENTIONS]-(e:Evidence)<-[:HAS_EVIDENCE]-(r:Resume)
WHERE e.status = 'demonstrated'
  AND e.months >= req.minimum_months
WITH r, count(DISTINCT s) AS qualified
RETURN r.id AS resume_id, qualified
ORDER BY qualified DESC, resume_id
LIMIT $limit
"""


EVIDENCE_QUERY = """
UNWIND $ids AS candidate_id
MATCH (r:Resume {id: candidate_id})
OPTIONAL MATCH
    (r)-[:HAS_EVIDENCE]->(e:Evidence)-[:MENTIONS]->(s:Skill)
RETURN r.id AS resume_id,
       r.embedding AS embedding,
       collect(
           CASE WHEN e IS NULL THEN null
           ELSE {
               skill: s.name,
               evidence_id: e.id,
               status: e.status,
               months: e.months,
               text: e.text
           }
           END
       ) AS evidence
"""


def score_candidate(required, preferred, evidence, vector_score):
    if not required:
        raise ValueError("At least one required skill is necessary.")

    if any(months <= 0 for months in required.values()):
        raise ValueError("Required experience must be positive.")

    if not np.isfinite(vector_score) or not 0 <= vector_score <= 1:
        raise ValueError("Invalid vector similarity.")

    demonstrated = {}

    for item in evidence:
        if item["status"] != "demonstrated":
            continue

        skill = item["skill"]

        if (
            skill not in demonstrated
            or item["months"] > demonstrated[skill]["months"]
        ):
            demonstrated[skill] = item

    matched = []
    missing = []
    attainment = []

    for skill, minimum in required.items():
        item = demonstrated.get(skill)
        actual = item["months"] if item else 0

        attainment.append(min(actual / minimum, 1.0))

        if actual >= minimum:
            matched.append({
                "skill": skill,
                "required_months": minimum,
                "actual_months": actual,
                "evidence_id": item["evidence_id"],
            })

        else:
            missing.append({
                "skill": skill,
                "required_months": minimum,
                "actual_months": actual,
            })

    preferred_matches = sorted(
        set(preferred).intersection(demonstrated)
    )

    coverage = len(matched) / len(required)
    experience = float(np.mean(attainment))

    preferred_coverage = (
        len(preferred_matches) / len(preferred)
        if preferred else 0.0
    )

    score = (
        0.65 * coverage
        + 0.15 * experience
        + 0.10 * preferred_coverage
        + 0.10 * vector_score
    )

    return {
        "score": round(score, 8),
        "required_coverage": coverage,
        "experience_attainment": experience,
        "preferred_coverage": preferred_coverage,
        "vector_similarity": vector_score,
        "all_requirements_met": len(missing) == 0,
        "matched_requirements": matched,
        "missing_requirements": missing,
        "preferred_matches": preferred_matches,
    }


def cosine_score(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)

    if (
        left.ndim != 1
        or right.ndim != 1
        or left.shape != right.shape
        or not np.isfinite(left).all()
        or not np.isfinite(right).all()
    ):
        raise ValueError("Invalid embedding pair.")

    denominator = np.linalg.norm(left) * np.linalg.norm(right)

    if denominator == 0:
        return 0.0

    similarity = float(np.dot(left, right) / denominator)

    return float(np.clip((1.0 + similarity) / 2.0, 0.0, 1.0))


def get_job_profile(driver, job_id):
    with driver.session(database="neo4j") as session:
        record = session.run(
            """
            MATCH (j:Job {id: $job_id})-[rel:REQUIRES|PREFERS]->(s:Skill)
            RETURN j.title AS title,
                   j.embedding AS embedding,
                   collect({
                       skill: s.name,
                       relationship: type(rel),
                       minimum_months: rel.minimum_months
                   }) AS requirements
            """,
            job_id=job_id,
        ).single()

        if record is None:
            raise ValueError(f"Unknown job: {job_id}")

        required = {
            item["skill"]: item["minimum_months"]
            for item in record["requirements"]
            if item["relationship"] == "REQUIRES"
        }

        preferred = [
            item["skill"]
            for item in record["requirements"]
            if item["relationship"] == "PREFERS"
        ]

        return {
            "job_id": job_id,
            "title": record["title"],
            "required": required,
            "preferred": sorted(preferred),
            "embedding": record["embedding"],
        }


def rank_candidates(driver, job_id, vector_k=300, graph_k=100, top_k=10):
    if graph_k <= 0 or top_k <= 0:
        raise ValueError("Candidate and result limits must be positive.")

    started = perf_counter()

    profile = get_job_profile(driver, job_id)

    semantic = vector_search(
        driver,
        profile["embedding"],
        k=vector_k,
    )

    vector_ids = {item["resume_id"] for item in semantic}

    with driver.session(database="neo4j") as session:
        graph_records = [
            dict(record)
            for record in session.run(
                GRAPH_CANDIDATE_QUERY,
                job_id=job_id,
                limit=graph_k,
            )
        ]

        graph_ids = {item["resume_id"] for item in graph_records}
        candidate_ids = sorted(vector_ids | graph_ids)

        evidence_records = [
            dict(record)
            for record in session.run(
                EVIDENCE_QUERY,
                ids=candidate_ids,
            )
        ]

    ranked = []

    for candidate in evidence_records:
        resume_id = candidate["resume_id"]

        similarity = cosine_score(
            profile["embedding"],
            candidate["embedding"],
        ) if candidate["embedding"] is not None else 0.0

        result = score_candidate(
            profile["required"],
            profile["preferred"],
            candidate["evidence"],
            similarity,
        )

        sources = []

        if resume_id in vector_ids:
            sources.append("vector")

        if resume_id in graph_ids:
            sources.append("graph")

        ranked.append({
            "resume_id": resume_id,
            "retrieval_sources": sources,
            **result,
        })

    ranked.sort(
        key=lambda item: (
            -item["required_coverage"],
            -item["score"],
            item["resume_id"],
        )
    )

    top = ranked[:top_k]

    for index, result in enumerate(top, start=1):
        result["rank"] = index

    return {
        "synthetic": True,
        "job": {
            key: value
            for key, value in profile.items()
            if key != "embedding"
        },
        "vector_candidates": len(vector_ids),
        "graph_candidates": len(graph_ids),
        "candidate_overlap": len(vector_ids & graph_ids),
        "unique_candidates": len(candidate_ids),
        "qualified_candidates": sum(
            item["all_requirements_met"] for item in ranked
        ),
        "top_results": top,
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", default="JOB-000001")
    parser.add_argument("--vector-k", type=int, default=300)
    parser.add_argument("--graph-k", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--report",
        default="reports/v2_ranking_example.json",
    )
    args = parser.parse_args()

    with GraphDatabase.driver(
        "bolt://127.0.0.1:7688",
        auth=("neo4j", os.environ["MA_RANK_NEO4J_PASSWORD"]),
    ) as driver:
        driver.verify_connectivity()

        report = rank_candidates(
            driver,
            args.job_id,
            args.vector_k,
            args.graph_k,
            args.top_k,
        )

    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
