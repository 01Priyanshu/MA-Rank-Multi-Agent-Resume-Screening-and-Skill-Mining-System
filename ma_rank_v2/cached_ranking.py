"""Low-latency ranking over a cached Neo4j graph projection."""

import argparse
import json
import os
from time import perf_counter

import numpy as np
from neo4j import GraphDatabase

from ma_rank_v2.graph_ranking import score_candidate

RESUME_PROJECTION = """
MATCH (r:Resume)
OPTIONAL MATCH
    (r)-[:HAS_EVIDENCE]->(e:Evidence)-[:MENTIONS]->(s:Skill)
RETURN r.id AS id,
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
ORDER BY id
"""


JOB_PROJECTION = """
MATCH (j:Job)-[rel:REQUIRES|PREFERS]->(s:Skill)
RETURN j.id AS id,
       j.title AS title,
       j.embedding AS embedding,
       collect({
           skill: s.name,
           relationship: type(rel),
           months: rel.minimum_months
       }) AS requirements
ORDER BY id
"""


class CachedGraphRanker:
    def __init__(self, driver):
        started = perf_counter()

        with driver.session(database="neo4j") as session:
            skills = [
                record["name"]
                for record in session.run(
                    "MATCH (s:Skill) RETURN s.name AS name ORDER BY name"
                )
            ]

            self.skill_lookup = {
                skill: index
                for index, skill in enumerate(skills)
            }

            resumes = [
                dict(record)
                for record in session.run(RESUME_PROJECTION)
            ]

            jobs = [
                dict(record)
                for record in session.run(JOB_PROJECTION)
            ]

        self.resume_ids = [
            resume["id"] for resume in resumes
        ]

        self.evidence = [
            resume["evidence"] for resume in resumes
        ]

        dimensions = len(jobs[0]["embedding"])

        self.months = np.zeros(
            (len(resumes), len(skills)),
            dtype=np.int16,
        )

        self.embeddings = np.zeros(
            (len(resumes), dimensions),
            dtype=np.float32,
        )

        for index, resume in enumerate(resumes):
            vector = resume["embedding"]

            if vector is not None:
                vector = np.asarray(vector, dtype=np.float32)

                if vector.shape != (dimensions,):
                    raise ValueError("Resume vector dimension mismatch.")

                if not np.isfinite(vector).all():
                    raise ValueError("Non-finite resume vector.")

                norm = np.linalg.norm(vector)

                if norm > 0:
                    self.embeddings[index] = vector / norm

            for item in resume["evidence"]:
                if item["status"] == "demonstrated":
                    column = self.skill_lookup[item["skill"]]

                    self.months[index, column] = max(
                        self.months[index, column],
                        item["months"],
                    )

        self.jobs = {}

        for job in jobs:
            required = {
                item["skill"]: item["months"]
                for item in job["requirements"]
                if item["relationship"] == "REQUIRES"
            }

            preferred = sorted(
                item["skill"]
                for item in job["requirements"]
                if item["relationship"] == "PREFERS"
            )

            vector = np.asarray(
                job["embedding"],
                dtype=np.float32,
            )

            norm = np.linalg.norm(vector)

            if (
                vector.shape != (dimensions,)
                or not np.isfinite(vector).all()
                or norm <= 0
            ):
                raise ValueError("Invalid job vector.")

            self.jobs[job["id"]] = {
                "title": job["title"],
                "required": required,
                "preferred": preferred,
                "required_columns": np.asarray([
                    self.skill_lookup[skill]
                    for skill in required
                ]),
                "minimum_months": np.asarray(
                    list(required.values()),
                    dtype=np.int16,
                ),
                "preferred_columns": np.asarray([
                    self.skill_lookup[skill]
                    for skill in preferred
                ], dtype=np.int64),
                "embedding": vector / norm,
            }

        self.build_seconds = perf_counter() - started

    def rank(self, job_id, top_k=10):
        if job_id not in self.jobs:
            raise ValueError(f"Unknown job: {job_id}")

        if not 1 <= top_k <= len(self.resume_ids):
            raise ValueError("Invalid ranking limit.")

        started = perf_counter()

        job = self.jobs[job_id]

        required_months = self.months[
            :, job["required_columns"]
        ]

        minimum = job["minimum_months"]

        satisfied = required_months >= minimum

        counts = np.count_nonzero(satisfied, axis=1)

        fully_qualified = np.flatnonzero(
            counts == len(minimum)
        )

        if len(fully_qualified) >= top_k:
            pool = fully_qualified

        else:
            cutoff = np.partition(
                counts,
                len(counts) - top_k,
            )[len(counts) - top_k]

            pool = np.flatnonzero(counts >= cutoff)

        coverage = counts[pool] / len(minimum)

        experience = np.minimum(
            required_months[pool] / minimum,
            1.0,
        ).mean(axis=1)

        preferred_columns = job["preferred_columns"]

        if len(preferred_columns):
            preferred_coverage = np.mean(
                self.months[np.ix_(pool, preferred_columns)] > 0,
                axis=1,
            )
        else:
            preferred_coverage = np.zeros(len(pool))

        vectors = self.embeddings[pool]

        similarities = np.clip(
            (vectors @ job["embedding"] + 1.0) / 2.0,
            0.0,
            1.0,
        )

        zero_vectors = np.linalg.norm(vectors, axis=1) == 0
        similarities[zero_vectors] = 0.0

        scores = (
            0.65 * coverage
            + 0.15 * experience
            + 0.10 * preferred_coverage
            + 0.10 * similarities
        )

        order = np.lexsort((
            pool,
            -np.round(scores, 8),
            -coverage,
        ))[:top_k]

        results = []

        for rank, position in enumerate(order, start=1):
            index = int(pool[position])

            explanation = score_candidate(
                job["required"],
                job["preferred"],
                self.evidence[index],
                float(similarities[position]),
            )

            results.append({
                "rank": rank,
                "resume_id": self.resume_ids[index],
                "retrieval_sources": ["cached_graph"],
                **explanation,
            })

        return {
            "synthetic": True,
            "retrieval_mode": "cached_graph_projection",
            "job_id": job_id,
            "candidates_shortlisted": len(pool),
            "qualified_candidates": len(fully_qualified),
            "top_results": results,
            "elapsed_ms": round(
                (perf_counter() - started) * 1000,
                3,
            ),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", default="JOB-000001")
    parser.add_argument("--repetitions", type=int, default=20)
    args = parser.parse_args()

    if args.repetitions <= 0:
        raise ValueError("Repetitions must be positive.")

    with GraphDatabase.driver(
        "bolt://127.0.0.1:7688",
        auth=("neo4j", os.environ["MA_RANK_NEO4J_PASSWORD"]),
    ) as driver:
        driver.verify_connectivity()
        ranker = CachedGraphRanker(driver)

    # No database calls or precomputed ranking responses below.
    ranker.rank(args.job_id)

    timings = []

    for _ in range(args.repetitions):
        result = ranker.rank(args.job_id)
        timings.append(result["elapsed_ms"])

    print(json.dumps({
        "retrieval_mode": "cached_graph_projection",
        "resumes_loaded": len(ranker.resume_ids),
        "jobs_loaded": len(ranker.jobs),
        "startup_seconds": ranker.build_seconds,
        "matrix_memory_mb": (
            ranker.months.nbytes + ranker.embeddings.nbytes
        ) / (1024 * 1024),
        "repetitions": args.repetitions,
        "median_latency_ms": float(np.median(timings)),
        "p95_latency_ms": float(np.percentile(timings, 95)),
        "top_10_qualified": sum(
            item["all_requirements_met"]
            for item in result["top_results"]
        ),
        "top_results": [
            {
                "rank": item["rank"],
                "resume_id": item["resume_id"],
                "score": item["score"],
            }
            for item in result["top_results"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
