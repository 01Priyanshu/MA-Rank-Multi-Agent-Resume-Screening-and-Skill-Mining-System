"""Benchmark cached graph retrieval against indexed BM25."""

import argparse
import json
import os
import random
from pathlib import Path
from time import perf_counter

import numpy as np
from neo4j import GraphDatabase

from ma_rank_v2.cached_ranking import CachedGraphRanker
from ma_rank_v2.evaluate_extraction import read_records
from ma_rank_v2.ranking_benchmark import (
    BM25,
    build_truth_matrix,
    ranking_metrics,
    relevance_labels,
    summarize,
)


def benchmark_cached(driver, data_dir, split, queries, seed):
    data_dir = Path(data_dir)

    if queries <= 0:
        raise ValueError("Query count must be positive.")

    resumes = read_records(
        data_dir / "resumes.jsonl", "resume_id"
    )
    jobs = read_records(
        data_dir / "jobs.jsonl", "job_id"
    )
    resume_truth = read_records(
        data_dir / "resume_truth.jsonl", "resume_id"
    )
    job_truth = read_records(
        data_dir / "job_truth.jsonl", "job_id"
    )

    ontology = json.loads(
        (data_dir / "ontology.json").read_text(encoding="utf-8")
    )

    resume_ids, lookup, truth_matrix = build_truth_matrix(
        resume_truth,
        ontology["skills"],
    )

    resume_lookup = {
        resume_id: index
        for index, resume_id in enumerate(resume_ids)
    }

    documents = [
        " ".join(
            item["text"]
            for item in resumes[resume_id]["passages"]
        )
        for resume_id in resume_ids
    ]

    started = perf_counter()
    baseline = BM25(documents)
    baseline_startup = perf_counter() - started

    ranker = CachedGraphRanker(driver)

    available = sorted(
        job_id
        for job_id, item in job_truth.items()
        if item["split"] == split
    )

    if not available:
        raise ValueError(f"No queries available for {split}")

    selected = random.Random(seed).sample(
        available,
        min(queries, len(available)),
    )

    warmup = [
        job_id for job_id, item in job_truth.items()
        if item["split"] == "train"
    ][:5]

    for job_id in warmup:
        baseline.search(jobs[job_id]["text"])
        ranker.rank(job_id)

    baseline_rows = []
    cached_rows = []

    def run_bm25(job_id):
        started = perf_counter()

        indices = baseline.search(
            jobs[job_id]["text"],
            k=10,
        )

        ids = [resume_ids[index] for index in indices]

        elapsed = (perf_counter() - started) * 1000

        return ids, elapsed

    def run_cached(job_id):
        started = perf_counter()

        result = ranker.rank(job_id, top_k=10)

        ids = [
            item["resume_id"]
            for item in result["top_results"]
        ]

        elapsed = (perf_counter() - started) * 1000

        return ids, elapsed

    for number, job_id in enumerate(selected, start=1):

        # Alternate execution order to reduce ordering bias.
        if number % 2:
            baseline_ids, baseline_ms = run_bm25(job_id)
            cached_ids, cached_ms = run_cached(job_id)
        else:
            cached_ids, cached_ms = run_cached(job_id)
            baseline_ids, baseline_ms = run_bm25(job_id)

        labels = relevance_labels(
            job_truth[job_id],
            lookup,
            truth_matrix,
        )

        baseline_metrics = ranking_metrics(
            baseline_ids,
            labels,
            resume_lookup,
        )

        cached_metrics = ranking_metrics(
            cached_ids,
            labels,
            resume_lookup,
        )

        baseline_rows.append({
            "job_id": job_id,
            "latency_ms": baseline_ms,
            **baseline_metrics,
        })

        cached_rows.append({
            "job_id": job_id,
            "latency_ms": cached_ms,
            **cached_metrics,
        })

        if number % 10 == 0 or number == len(selected):
            print(f"Evaluated {number}/{len(selected)} jobs")

    bm25 = summarize(baseline_rows)
    cached = summarize(cached_rows)

    baseline_latency = bm25["median_latency_ms"]
    cached_latency = cached["median_latency_ms"]

    reduction = (
        1 - cached_latency / baseline_latency
    ) * 100

    return {
        "synthetic": True,
        "split": split,
        "seed": seed,
        "corpus_size": len(resume_ids),
        "queries_evaluated": len(selected),
        "available_queries": len(available),
        "retrieval_mode": "cached_graph_projection",
        "bm25_startup_seconds": baseline_startup,
        "cached_graph_startup_seconds": ranker.build_seconds,
        "cached_matrix_memory_mb": (
            ranker.months.nbytes + ranker.embeddings.nbytes
        ) / (1024 * 1024),
        "relevance_definition": (
            "All required skills must meet synthetic experience thresholds. "
            "Preferred skills determine graded relevance."
        ),
        "mean_oracle_precision_ceiling": float(np.mean([
            row["oracle_precision_ceiling"]
            for row in cached_rows
        ])),
        "bm25": bm25,
        "cached_ma_rank": cached,
        "median_latency_reduction_percent": reduction,
        "median_speedup": baseline_latency / cached_latency,
        "precision_target_met": cached["precision_at_10"] >= 0.90,
        "latency_target_met": reduction >= 50,
        "bm25_queries": baseline_rows,
        "cached_queries": cached_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data_v2")
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
    )
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--report",
        default="reports/v2_cached_validation.json",
    )
    args = parser.parse_args()

    with GraphDatabase.driver(
        "bolt://127.0.0.1:7688",
        auth=("neo4j", os.environ["MA_RANK_NEO4J_PASSWORD"]),
    ) as driver:
        driver.verify_connectivity()

        report = benchmark_cached(
            driver,
            args.data_dir,
            args.split,
            args.queries,
            args.seed,
        )

    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(json.dumps({
        key: value
        for key, value in report.items()
        if key not in ("bm25_queries", "cached_queries")
    }, indent=2))


if __name__ == "__main__":
    main()
