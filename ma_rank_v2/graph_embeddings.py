"""Learn graph-derived embeddings from Neo4j skill relationships."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from neo4j import GraphDatabase

from ma_rank_v2.graph_ingestion import batches, write_query


def normalize_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    return np.divide(
        matrix,
        norms,
        out=np.zeros_like(matrix),
        where=norms > 0,
    )


def build_adjacency(skills, edges):
    if len(skills) != len(set(skills)):
        raise ValueError("Duplicate skill names.")

    lookup = {skill: index for index, skill in enumerate(skills)}
    adjacency = np.zeros((len(skills), len(skills)))

    for source, target, weight in edges:
        if source not in lookup or target not in lookup:
            raise ValueError("Unknown skill in graph edge.")

        if source == target or not np.isfinite(weight) or weight <= 0:
            raise ValueError("Invalid graph edge.")

        i, j = lookup[source], lookup[target]

        adjacency[i, j] += weight
        adjacency[j, i] += weight

    return adjacency


def graph_embeddings(adjacency, dimensions=32, walk_steps=3):
    adjacency = np.asarray(adjacency, dtype=np.float64)

    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("Adjacency matrix must be square.")

    if not 1 <= dimensions <= adjacency.shape[0]:
        raise ValueError("Invalid embedding dimensions.")

    if walk_steps < 1:
        raise ValueError("Walk steps must be positive.")

    if (
        not np.isfinite(adjacency).all()
        or np.any(adjacency < 0)
        or not np.allclose(adjacency, adjacency.T)
    ):
        raise ValueError("Expected a finite, symmetric weighted graph.")

    size = adjacency.shape[0]
    identity = np.eye(size)

    # Self-loops protect isolated skills.
    weighted = adjacency + identity

    degree = weighted.sum(axis=1)
    transition = weighted / degree[:, None]

    # Lazy random walk retains part of the original skill identity.
    transition = 0.35 * identity + 0.65 * transition

    current = identity.copy()
    context = np.zeros_like(transition)

    for _ in range(walk_steps):
        current = current @ transition
        context += current

    context /= walk_steps
    context = 0.5 * identity + 0.5 * context

    # Positive pointwise mutual information.
    stationary = degree / degree.sum()

    ppmi = np.maximum(
        np.log(np.maximum(context, 1e-12) / stationary[None, :]),
        0.0,
    )

    # Compress the diffusion representation using SVD.
    left, values, _ = np.linalg.svd(ppmi, full_matrices=False)

    left = left[:, :dimensions].copy()

    # Stabilize singular-vector signs for reproducible output.
    for column in range(dimensions):
        pivot = np.argmax(np.abs(left[:, column]))

        if left[pivot, column] < 0:
            left[:, column] *= -1

    embeddings = left * np.sqrt(values[:dimensions])

    return normalize_rows(embeddings)


def pool_embedding(items, lookup, embeddings):
    vector = np.zeros(embeddings.shape[1])

    for skill, weight in items:
        if skill not in lookup:
            raise ValueError(f"Unknown skill: {skill}")

        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Invalid skill weight.")

        vector += weight * embeddings[lookup[skill]]

    norm = np.linalg.norm(vector)

    if norm == 0:
        return None

    return (vector / norm).tolist()


RESUME_QUERY = """
MATCH (r:Resume)
OPTIONAL MATCH
    (r)-[:HAS_EVIDENCE]->(e:Evidence)-[:MENTIONS]->(s:Skill)
WHERE e.status = 'demonstrated'
RETURN r.id AS id,
       collect(
           CASE WHEN s IS NULL THEN null
           ELSE {skill: s.name, months: e.months}
           END
       ) AS skills
ORDER BY id
"""


JOB_QUERY = """
MATCH (j:Job)-[rel:REQUIRES|PREFERS]->(s:Skill)
RETURN j.id AS id,
       collect({
           skill: s.name,
           weight: CASE type(rel)
               WHEN 'REQUIRES' THEN 1.0
               ELSE 0.25
           END
       }) AS skills
ORDER BY id
"""


def create_embeddings(driver, dimensions=32, walk_steps=3):
    started = perf_counter()

    with driver.session(database="neo4j") as session:
        skills = [
            record["name"]
            for record in session.run(
                "MATCH (s:Skill) RETURN s.name AS name ORDER BY name"
            )
        ]

        edges = [
            (record["source"], record["target"], record["weight"])
            for record in session.run("""
                MATCH (a:Skill)-[r:CO_OCCURS]->(b:Skill)
                RETURN a.name AS source,
                       b.name AS target,
                       r.weight AS weight
            """)
        ]

        adjacency = build_adjacency(skills, edges)

        embeddings = graph_embeddings(
            adjacency,
            dimensions=dimensions,
            walk_steps=walk_steps,
        )

        lookup = {
            skill: index for index, skill in enumerate(skills)
        }

        skill_rows = [
            {
                "name": skill,
                "embedding": embeddings[index].tolist(),
            }
            for index, skill in enumerate(skills)
        ]

        write_query(
            session,
            """
            UNWIND $rows AS row
            MATCH (s:Skill {name: row.name})
            SET s.embedding = row.embedding
            """,
            rows=skill_rows,
        )

        resume_rows = []

        for record in session.run(RESUME_QUERY):
            items = [
                (
                    item["skill"],
                    1.0 + 0.25 * np.log1p(item["months"] / 12),
                )
                for item in record["skills"]
            ]

            resume_rows.append({
                "id": record["id"],
                "embedding": pool_embedding(items, lookup, embeddings),
            })

        for batch in batches(resume_rows, 500):
            write_query(
                session,
                """
                UNWIND $rows AS row
                MATCH (r:Resume {id: row.id})
                SET r.embedding = row.embedding
                """,
                rows=batch,
            )

        job_rows = []

        for record in session.run(JOB_QUERY):
            items = [
                (item["skill"], item["weight"])
                for item in record["skills"]
            ]

            job_rows.append({
                "id": record["id"],
                "embedding": pool_embedding(items, lookup, embeddings),
            })

        for batch in batches(job_rows, 500):
            write_query(
                session,
                """
                UNWIND $rows AS row
                MATCH (j:Job {id: row.id})
                SET j.embedding = row.embedding
                """,
                rows=batch,
            )

        similarities = embeddings @ embeddings.T
        nearest = {}

        for skill in ("Python", "SQL", "Neo4j", "Power BI"):
            if skill not in lookup:
                continue

            index = lookup[skill]
            scores = similarities[index].copy()
            scores[index] = -np.inf

            neighbors = np.argsort(-scores)[:5]

            nearest[skill] = [
                {
                    "skill": skills[int(other)],
                    "similarity": round(float(scores[other]), 6),
                }
                for other in neighbors
            ]

        stored_counts = {}

        for label in ("Skill", "Resume", "Job"):
            result = session.run(
                f"MATCH (n:{label}) "
                "WHERE n.embedding IS NOT NULL "
                "AND size(n.embedding) = $dimensions "
                "RETURN count(n) AS count",
                dimensions=dimensions,
            ).single(strict=True)

            stored_counts[label] = result["count"]

    return {
        "synthetic": True,
        "algorithm": "Random-walk diffusion + PPMI + SVD",
        "embedding_dimensions": dimensions,
        "random_walk_steps": walk_steps,
        "skill_nodes": len(skills),
        "co_occurrence_edges": len(edges),
        "resume_vectors": sum(
            row["embedding"] is not None for row in resume_rows
        ),
        "resume_vectors_skipped": sum(
            row["embedding"] is None for row in resume_rows
        ),
        "job_vectors": sum(
            row["embedding"] is not None for row in job_rows
        ),
        "neo4j_stored_vectors": stored_counts,
        "finite_skill_embeddings": bool(np.isfinite(embeddings).all()),
        "normalized_skill_embeddings": bool(
            np.allclose(np.linalg.norm(embeddings, axis=1), 1.0)
        ),
        "nearest_skills": nearest,
        "elapsed_seconds": round(perf_counter() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimensions", type=int, default=32)
    parser.add_argument("--walk-steps", type=int, default=3)
    parser.add_argument(
        "--report",
        default="reports/v2_graph_embeddings.json",
    )
    args = parser.parse_args()

    with GraphDatabase.driver(
        "bolt://127.0.0.1:7688",
        auth=("neo4j", os.environ["MA_RANK_NEO4J_PASSWORD"]),
    ) as driver:
        driver.verify_connectivity()

        report = create_embeddings(
            driver,
            dimensions=args.dimensions,
            walk_steps=args.walk_steps,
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
