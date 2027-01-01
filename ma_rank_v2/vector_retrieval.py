"""Native Neo4j vector retrieval for graph-derived embeddings."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from neo4j import GraphDatabase

INDEX_NAME = "resume_embedding_v2"


def ensure_index(driver, dimensions=32):
    if not isinstance(dimensions, int) or dimensions <= 0:
        raise ValueError("Invalid vector dimensions.")

    with driver.session(database="neo4j") as session:
        session.run(f"""
            CREATE VECTOR INDEX {INDEX_NAME} IF NOT EXISTS
            FOR (r:Resume)
            ON (r.embedding)
            OPTIONS {{
                indexConfig: {{
                    `vector.dimensions`: {dimensions},
                    `vector.similarity_function`: 'cosine'
                }}
            }}
        """).consume()

        session.run(
            "CALL db.awaitIndex($name, 120)",
            name=INDEX_NAME,
        ).consume()

        record = session.run(
            """
            SHOW VECTOR INDEXES
            YIELD name, state, populationPercent, options
            WHERE name = $name
            RETURN name, state, populationPercent, options
            """,
            name=INDEX_NAME,
        ).single(strict=True)

        result = dict(record)

        config = result["options"]["indexConfig"]

        if result["state"] != "ONLINE":
            raise RuntimeError("Vector index is not online.")

        if config["vector.dimensions"] != dimensions:
            raise RuntimeError("Vector index dimension mismatch.")

        if config["vector.similarity_function"].lower() != "cosine":
            raise RuntimeError("Vector index must use cosine similarity.")

        return {
            "name": result["name"],
            "state": result["state"],
            "population_percent": result["populationPercent"],
            "dimensions": dimensions,
            "similarity_function": "cosine",
        }


def validate_vector(vector, dimensions=32):
    array = np.asarray(vector, dtype=np.float64)

    if array.shape != (dimensions,):
        raise ValueError("Vector dimension mismatch.")

    if not np.isfinite(array).all():
        raise ValueError("Vector contains non-finite values.")

    norm = np.linalg.norm(array)

    if norm <= 0:
        raise ValueError("Zero vectors are not supported.")

    return (array / norm).tolist()


def get_job_embedding(driver, job_id):
    with driver.session(database="neo4j") as session:
        record = session.run(
            """
            MATCH (j:Job {id: $job_id})
            RETURN j.embedding AS embedding
            """,
            job_id=job_id,
        ).single()

        if record is None or record["embedding"] is None:
            raise ValueError(f"Missing job embedding: {job_id}")

        return record["embedding"]


def vector_search(driver, vector, k=100, dimensions=32):
    if not isinstance(k, int) or not 1 <= k <= 12000:
        raise ValueError("k must be between 1 and 12000.")

    embedding = validate_vector(vector, dimensions)

    with driver.session(database="neo4j") as session:
        records = session.run(
            """
            CALL db.index.vector.queryNodes(
                $index_name,
                $k,
                $embedding
            )
            YIELD node, score
            RETURN node.id AS resume_id,
                   score AS vector_score
            ORDER BY vector_score DESC, resume_id
            """,
            index_name=INDEX_NAME,
            k=k,
            embedding=embedding,
        )

        return [dict(record) for record in records]


def search_for_job(driver, job_id, k=100, dimensions=32):
    vector = get_job_embedding(driver, job_id)

    return vector_search(
        driver,
        vector,
        k=k,
        dimensions=dimensions,
    )


def load_resume_vectors(driver):
    with driver.session(database="neo4j") as session:
        records = [
            dict(record)
            for record in session.run("""
                MATCH (r:Resume)
                WHERE r.embedding IS NOT NULL
                RETURN r.id AS resume_id,
                       r.embedding AS embedding
                ORDER BY resume_id
            """)
        ]

    ids = [record["resume_id"] for record in records]

    matrix = np.asarray(
        [record["embedding"] for record in records],
        dtype=np.float64,
    )

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    if np.any(norms <= 0) or not np.isfinite(matrix).all():
        raise ValueError("Invalid stored resume embedding.")

    return ids, matrix / norms


def exact_search(ids, matrix, vector, k):
    vector = np.asarray(vector, dtype=np.float64)

    scores = matrix @ vector

    indices = np.argsort(-scores, kind="stable")[:k]

    return [ids[int(index)] for index in indices]


def benchmark_index(driver, job_ids, k=100, dimensions=32):
    index = ensure_index(driver, dimensions)

    resume_ids, resume_matrix = load_resume_vectors(driver)
    results = []

    for job_id in job_ids:
        vector = validate_vector(
            get_job_embedding(driver, job_id),
            dimensions,
        )

        # Warm up the index before measuring.
        vector_search(driver, vector, k, dimensions)

        started = perf_counter()
        approximate = vector_search(driver, vector, k, dimensions)
        elapsed_ms = (perf_counter() - started) * 1000

        exact = exact_search(
            resume_ids,
            resume_matrix,
            vector,
            k,
        )

        approximate_ids = {
            item["resume_id"] for item in approximate
        }

        recall = len(approximate_ids.intersection(exact)) / len(exact)

        results.append({
            "job_id": job_id,
            "requested_candidates": k,
            "returned_candidates": len(approximate),
            "ann_recall_at_k": recall,
            "query_latency_ms": round(elapsed_ms, 3),
            "top_5": approximate[:5],
        })

    return {
        "synthetic": True,
        "index": index,
        "indexed_resume_vectors": len(resume_ids),
        "candidate_pool_size": k,
        "queries_evaluated": len(results),
        "mean_ann_recall": float(np.mean([
            result["ann_recall_at_k"] for result in results
        ])),
        "median_ann_latency_ms": float(np.median([
            result["query_latency_ms"] for result in results
        ])),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--dimensions", type=int, default=32)
    parser.add_argument(
        "--report",
        default="reports/v2_vector_retrieval.json",
    )
    args = parser.parse_args()

    with GraphDatabase.driver(
        "bolt://127.0.0.1:7688",
        auth=("neo4j", os.environ["MA_RANK_NEO4J_PASSWORD"]),
    ) as driver:
        driver.verify_connectivity()

        report = benchmark_index(
            driver,
            job_ids=[
                "JOB-000001",
                "JOB-001000",
                "JOB-003000",
                "JOB-005000",
                "JOB-006000",
            ],
            k=args.k,
            dimensions=args.dimensions,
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
