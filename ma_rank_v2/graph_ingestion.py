"""Populate Neo4j with synthetic documents and skill relationships."""

import argparse
import hashlib
import json
import os
from itertools import islice
from pathlib import Path
from time import perf_counter

from neo4j import GraphDatabase

CONSTRAINTS = [
    ("CREATE CONSTRAINT resume_id IF NOT EXISTS "
    "FOR (n:Resume) REQUIRE n.id IS UNIQUE"),

    ("CREATE CONSTRAINT job_id IF NOT EXISTS "
    "FOR (n:Job) REQUIRE n.id IS UNIQUE"),

    ("CREATE CONSTRAINT skill_name IF NOT EXISTS "
    "FOR (n:Skill) REQUIRE n.name IS UNIQUE"),

    ("CREATE CONSTRAINT evidence_id IF NOT EXISTS "
    "FOR (n:Evidence) REQUIRE n.id IS UNIQUE"),

    ("CREATE CONSTRAINT dataset_id IF NOT EXISTS "
    "FOR (n:Dataset) REQUIRE n.id IS UNIQUE"),
]


RESUME_QUERY = """
UNWIND $rows AS row
MERGE (r:Resume {id: row.resume_id})
SET r.synthetic = true
WITH row, r
UNWIND row.evidence AS item
MATCH (s:Skill {name: item.skill})
MERGE (e:Evidence {id: item.evidence_id})
SET e.text = item.text,
    e.status = item.status,
    e.months = item.months,
    e.start = item.start,
    e.end = item.end,
    e.matched_text = item.matched_text
MERGE (r)-[:HAS_EVIDENCE]->(e)
MERGE (e)-[:MENTIONS]->(s)
"""


REQUIRED_QUERY = """
UNWIND $rows AS row
MERGE (j:Job {id: row.job_id})
SET j.title = row.title,
    j.synthetic = true
WITH row, j
UNWIND row.required AS item
MATCH (s:Skill {name: item.skill})
MERGE (j)-[rel:REQUIRES]->(s)
SET rel.minimum_months = item.months
"""


PREFERRED_QUERY = """
UNWIND $rows AS row
MATCH (j:Job {id: row.job_id})
UNWIND row.preferred AS skill
MATCH (s:Skill {name: skill})
MERGE (j)-[:PREFERS]->(s)
"""


COOCCURRENCE_QUERY = """
MATCH (r:Resume)-[:HAS_EVIDENCE]->(e1:Evidence)-[:MENTIONS]->(s1:Skill)
MATCH (r)-[:HAS_EVIDENCE]->(e2:Evidence)-[:MENTIONS]->(s2:Skill)
WHERE e1.status = 'demonstrated'
  AND e2.status = 'demonstrated'
  AND s1.name < s2.name
WITH s1, s2, count(DISTINCT r) AS frequency
MERGE (s1)-[rel:CO_OCCURS]->(s2)
SET rel.weight = frequency
"""


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def batches(records, size):
    if size <= 0:
        raise ValueError("Batch size must be positive.")

    iterator = iter(records)

    while batch := list(islice(iterator, size)):
        yield batch


def dataset_fingerprint(data_dir):
    digest = hashlib.sha256()

    for filename in (
        "ontology.json",
        "resumes_extracted.jsonl",
        "jobs_extracted.jsonl",
    ):
        digest.update(filename.encode())

        with (data_dir / filename).open("rb") as source:
            for chunk in iter(lambda: source.read(65536), b""):
                digest.update(chunk)

    return digest.hexdigest()


def write_query(session, query, **parameters):
    return session.execute_write(
        lambda tx: tx.run(query, **parameters).consume()
    )


def scalar(session, query):
    return session.run(query).single(strict=True)[0]


def import_graph(driver, data_dir, batch_size=500):
    data_dir = Path(data_dir)
    started = perf_counter()

    fingerprint = dataset_fingerprint(data_dir)

    ontology = json.loads(
        (data_dir / "ontology.json").read_text(encoding="utf-8")
    )

    expected = {
        "resumes": 0,
        "jobs": 0,
        "skills": len(ontology["skills"]),
        "evidence": 0,
        "has_evidence": 0,
        "mentions": 0,
        "requires": 0,
        "prefers": 0,
        "co_occurrence_weight": 0,
    }

    with driver.session(database="neo4j") as session:

        for query in CONSTRAINTS:
            write_query(session, query)

        marker = session.run(
            """
            MERGE (d:Dataset {id: 'ma-rank-v2'})
            ON CREATE SET d.fingerprint = $fingerprint
            RETURN d.fingerprint AS fingerprint
            """,
            fingerprint=fingerprint,
        ).single(strict=True)["fingerprint"]

        if marker != fingerprint:
            raise ValueError(
                "Database contains a different dataset. "
                "Use a separate research database or volume."
            )

        write_query(
            session,
            """
            UNWIND $skills AS skill
            MERGE (s:Skill {name: skill})
            """,
            skills=ontology["skills"],
        )

        for batch in batches(
            read_jsonl(data_dir / "resumes_extracted.jsonl"),
            batch_size,
        ):
            write_query(session, RESUME_QUERY, rows=batch)

            expected["resumes"] += len(batch)

            for resume in batch:
                evidence = resume["evidence"]
                count = len(evidence)

                expected["evidence"] += count
                expected["has_evidence"] += count
                expected["mentions"] += count

                demonstrated = {
                    item["skill"]
                    for item in evidence
                    if item["status"] == "demonstrated"
                }

                n = len(demonstrated)
                expected["co_occurrence_weight"] += n * (n - 1) // 2

            print(f"Imported resumes: {expected['resumes']}")

        for batch in batches(
            read_jsonl(data_dir / "jobs_extracted.jsonl"),
            batch_size,
        ):
            prepared = []

            for job in batch:
                prepared.append({
                    **job,
                    "required": [
                        {"skill": skill, "months": months}
                        for skill, months in job["required"].items()
                    ],
                })

                expected["requires"] += len(job["required"])
                expected["prefers"] += len(job["preferred"])

            write_query(session, REQUIRED_QUERY, rows=prepared)
            write_query(session, PREFERRED_QUERY, rows=prepared)

            expected["jobs"] += len(batch)

            print(f"Imported jobs: {expected['jobs']}")

        print("Building weighted skill co-occurrence graph...")
        write_query(session, COOCCURRENCE_QUERY)

        queries = {
            "resumes": "MATCH (n:Resume) RETURN count(n)",
            "jobs": "MATCH (n:Job) RETURN count(n)",
            "skills": "MATCH (n:Skill) RETURN count(n)",
            "evidence": "MATCH (n:Evidence) RETURN count(n)",
            "has_evidence": (
                "MATCH ()-[r:HAS_EVIDENCE]->() RETURN count(r)"
            ),
            "mentions": "MATCH ()-[r:MENTIONS]->() RETURN count(r)",
            "requires": "MATCH ()-[r:REQUIRES]->() RETURN count(r)",
            "prefers": "MATCH ()-[r:PREFERS]->() RETURN count(r)",
            "co_occurrence_weight": (
                "MATCH ()-[r:CO_OCCURS]->() "
                "RETURN coalesce(sum(r.weight), 0)"
            ),
        }

        actual = {
            name: scalar(session, query)
            for name, query in queries.items()
        }

        co_occurrence_edges = scalar(
            session,
            "MATCH ()-[r:CO_OCCURS]->() RETURN count(r)",
        )

        relationships = scalar(
            session,
            "MATCH ()-[r]->() RETURN count(r)",
        )

        top_pairs = [
            dict(record)
            for record in session.run("""
                MATCH (a:Skill)-[r:CO_OCCURS]->(b:Skill)
                RETURN a.name AS skill_a,
                       b.name AS skill_b,
                       r.weight AS frequency
                ORDER BY frequency DESC, skill_a, skill_b
                LIMIT 10
            """)
        ]

    failures = {
        key: {"expected": expected[key], "actual": actual[key]}
        for key in expected
        if expected[key] != actual[key]
    }

    return {
        "synthetic": True,
        "dataset_fingerprint": fingerprint,
        "batch_size": batch_size,
        "domain_nodes": sum(
            actual[key] for key in ("resumes", "jobs", "skills", "evidence")
        ),
        "total_relationships": relationships,
        "co_occurrence_edges": co_occurrence_edges,
        "actual_counts": actual,
        "expected_counts": expected,
        "validation_passed": not failures,
        "validation_failures": failures,
        "top_skill_pairs": top_pairs,
        "elapsed_seconds": round(perf_counter() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data_v2")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument(
        "--report",
        default="reports/v2_graph_ingestion.json",
    )
    args = parser.parse_args()

    password = os.environ["MA_RANK_NEO4J_PASSWORD"]

    with GraphDatabase.driver(
        "bolt://127.0.0.1:7688",
        auth=("neo4j", password),
    ) as driver:
        driver.verify_connectivity()

        report = import_graph(
            driver,
            args.data_dir,
            args.batch_size,
        )

    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    if not report["validation_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
