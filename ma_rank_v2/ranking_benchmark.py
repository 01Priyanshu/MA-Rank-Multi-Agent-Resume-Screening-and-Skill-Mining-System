"""Comparative synthetic ranking evaluation using independent labels."""

import argparse
import json
import os
import random
from pathlib import Path
from time import perf_counter

import numpy as np
from neo4j import GraphDatabase
from sklearn.feature_extraction.text import CountVectorizer

from ma_rank_v2.evaluate_extraction import read_records
from ma_rank_v2.graph_ranking import rank_candidates


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.vectorizer = CountVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b",
        )

        counts = self.vectorizer.fit_transform(documents).astype(
            np.float64
        ).tocsr()

        document_count = counts.shape[0]

        lengths = np.asarray(
            counts.sum(axis=1)
        ).ravel()

        average_length = max(float(lengths.mean()), 1.0)

        document_frequency = np.asarray(
            (counts > 0).sum(axis=0)
        ).ravel()

        idf = np.log1p(
            (document_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )

        row_indices = np.repeat(
            np.arange(document_count),
            np.diff(counts.indptr),
        )

        frequencies = counts.data.copy()

        denominator = frequencies + k1 * (
            1 - b + b * lengths[row_indices] / average_length
        )

        counts.data = (
            idf[counts.indices]
            * frequencies
            * (k1 + 1)
            / denominator
        )

        self.matrix = counts

    def search(self, query, k=10):
        vector = self.vectorizer.transform([query]).astype(np.float64)
        vector.data[:] = 1.0

        scores = (
            self.matrix @ vector.T
        ).toarray().ravel()

        return np.argsort(-scores, kind="stable")[:k].tolist()


def build_truth_matrix(resumes, skill_names):
    resume_ids = sorted(resumes)
    lookup = {
        skill: index for index, skill in enumerate(skill_names)
    }

    matrix = np.zeros(
        (len(resume_ids), len(skill_names)),
        dtype=np.int16,
    )

    for index, resume_id in enumerate(resume_ids):
        for item in resumes[resume_id]["skills"]:
            if item["status"] == "demonstrated":
                column = lookup[item["skill"]]

                matrix[index, column] = max(
                    matrix[index, column],
                    item["months"],
                )

    return resume_ids, lookup, matrix


def relevance_labels(job, lookup, matrix):
    requirements = job["required"]

    columns = [lookup[skill] for skill in requirements]

    minimum = np.asarray(
        list(requirements.values()),
        dtype=np.int16,
    )

    qualified = np.all(
        matrix[:, columns] >= minimum,
        axis=1,
    )

    preferred = [lookup[skill] for skill in job["preferred"]]

    preferred_matches = (
        np.sum(matrix[:, preferred] > 0, axis=1)
        if preferred else np.zeros(len(matrix))
    )

    # Grade 0: missing at least one required qualification.
    # Grade 1: all required qualifications met.
    # Grades 2-3: additional preferred skills demonstrated.
    return np.where(qualified, 1 + preferred_matches, 0)


def dcg(grades):
    grades = np.asarray(grades, dtype=np.float64)

    if len(grades) == 0:
        return 0.0

    discounts = np.log2(np.arange(len(grades)) + 2)

    return float(np.sum((2 ** grades - 1) / discounts))


def ranking_metrics(ranked_ids, labels, resume_lookup, k=10):
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("Duplicate ranked resume IDs.")

    ranked = [
        labels[resume_lookup[resume_id]]
        for resume_id in ranked_ids[:k]
    ]

    relevant = int(np.sum(np.asarray(ranked) > 0))
    total_relevant = int(np.sum(labels > 0))

    ideal = np.sort(labels)[::-1][:k]
    ideal_dcg = dcg(ideal)

    return {
        "precision_at_10": relevant / k,
        "ndcg_at_10": (
            dcg(ranked) / ideal_dcg if ideal_dcg else 0.0
        ),
        "recall_at_10": (
            relevant / total_relevant if total_relevant else 0.0
        ),
        "total_relevant": total_relevant,
        "oracle_precision_ceiling": min(total_relevant, k) / k,
    }


def summarize(rows):
    latencies = [
        row["latency_ms"] for row in rows
    ]

    return {
        "precision_at_10": float(np.mean([
            row["precision_at_10"] for row in rows
        ])),
        "ndcg_at_10": float(np.mean([
            row["ndcg_at_10"] for row in rows
        ])),
        "recall_at_10": float(np.mean([
            row["recall_at_10"] for row in rows
        ])),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "mean_latency_ms": float(np.mean(latencies)),
    }


def benchmark(
    driver,
    data_dir,
    split="validation",
    query_count=30,
    seed=42,
    vector_k=300,
    graph_k=100,
):
    data_dir = Path(data_dir)

    if query_count <= 0:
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

    resume_ids, skill_lookup, truth_matrix = build_truth_matrix(
        resume_truth,
        ontology["skills"],
    )

    resume_lookup = {
        resume_id: index
        for index, resume_id in enumerate(resume_ids)
    }

    documents = [
        " ".join(
            passage["text"]
            for passage in resumes[resume_id]["passages"]
        )
        for resume_id in resume_ids
    ]

    started = perf_counter()
    baseline = BM25(documents)
    baseline_build_seconds = perf_counter() - started

    available = sorted(
        job_id
        for job_id, item in job_truth.items()
        if item["split"] == split
    )

    if not available:
        raise ValueError(f"No jobs available for split: {split}")

    selected = random.Random(seed).sample(
        available,
        min(query_count, len(available)),
    )

    # Warm both systems using a training query outside evaluation.
    warmup_id = next(
        job_id for job_id, item in job_truth.items()
        if item["split"] == "train"
    )

    baseline.search(jobs[warmup_id]["text"])

    rank_candidates(
        driver,
        warmup_id,
        vector_k=vector_k,
        graph_k=graph_k,
    )

    baseline_results = []
    graph_results = []
    ceilings = []

    for index, job_id in enumerate(selected, start=1):
        labels = relevance_labels(
            job_truth[job_id],
            skill_lookup,
            truth_matrix,
        )

        started = perf_counter()

        baseline_indices = baseline.search(
            jobs[job_id]["text"],
            k=10,
        )

        baseline_ids = [
            resume_ids[item] for item in baseline_indices
        ]

        baseline_ms = (perf_counter() - started) * 1000

        started = perf_counter()

        ranking = rank_candidates(
            driver,
            job_id,
            vector_k=vector_k,
            graph_k=graph_k,
            top_k=10,
        )

        graph_ids = [
            item["resume_id"]
            for item in ranking["top_results"]
        ]

        graph_ms = (perf_counter() - started) * 1000

        baseline_row = ranking_metrics(
            baseline_ids,
            labels,
            resume_lookup,
        )

        graph_row = ranking_metrics(
            graph_ids,
            labels,
            resume_lookup,
        )

        baseline_results.append({
            "job_id": job_id,
            "latency_ms": baseline_ms,
            **baseline_row,
        })

        graph_results.append({
            "job_id": job_id,
            "latency_ms": graph_ms,
            **graph_row,
        })

        ceilings.append(graph_row["oracle_precision_ceiling"])

        print(
            f"[{index}/{len(selected)}] {job_id} | "
            f"BM25 P@10={baseline_row['precision_at_10']:.2f} | "
            f"MA-Rank P@10={graph_row['precision_at_10']:.2f} | "
            f"latency={graph_ms:.1f}ms"
        )

    baseline_summary = summarize(baseline_results)
    graph_summary = summarize(graph_results)

    baseline_latency = baseline_summary["median_latency_ms"]
    graph_latency = graph_summary["median_latency_ms"]

    reduction = (
        (baseline_latency - graph_latency) / baseline_latency
    ) * 100 if baseline_latency else 0.0

    return {
        "synthetic": True,
        "split": split,
        "seed": seed,
        "corpus_size": len(resume_ids),
        "queries_evaluated": len(selected),
        "available_queries": len(available),
        "vector_k": vector_k,
        "graph_k": graph_k,
        "relevance_definition": (
            "All required skills must meet synthetic experience thresholds. "
            "Preferred skills determine graded relevance."
        ),
        "baseline_index_build_seconds": baseline_build_seconds,
        "mean_oracle_precision_ceiling": float(np.mean(ceilings)),
        "bm25": baseline_summary,
        "ma_rank": graph_summary,
        "median_latency_reduction_percent": reduction,
        "precision_target_met": (
            graph_summary["precision_at_10"] >= 0.90
        ),
        "latency_target_met": reduction >= 50.0,
        "bm25_queries": baseline_results,
        "ma_rank_queries": graph_results,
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
    parser.add_argument("--vector-k", type=int, default=300)
    parser.add_argument("--graph-k", type=int, default=100)
    parser.add_argument(
        "--report",
        default="reports/v2_validation_benchmark.json",
    )
    args = parser.parse_args()

    with GraphDatabase.driver(
        "bolt://127.0.0.1:7688",
        auth=("neo4j", os.environ["MA_RANK_NEO4J_PASSWORD"]),
    ) as driver:
        driver.verify_connectivity()

        report = benchmark(
            driver,
            args.data_dir,
            args.split,
            args.queries,
            args.seed,
            args.vector_k,
            args.graph_k,
        )

    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    summary = {
        key: value
        for key, value in report.items()
        if key not in ("bm25_queries", "ma_rank_queries")
    }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
