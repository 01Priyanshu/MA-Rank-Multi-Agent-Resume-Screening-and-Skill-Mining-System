"""Register measured retrieval benchmarks in local MLflow."""

import argparse
import hashlib
import json
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

REPORTS = [
    "reports/v2_validation_benchmark.json",
    "reports/v2_cached_validation.json",
    "reports/v2_cached_test.json",
]


def register_report(path, experiment_id, client):
    path = Path(path)

    report = json.loads(
        path.read_text(encoding="utf-8")
    )

    if report.get("synthetic") is not True:
        raise ValueError("Expected a synthetic research benchmark.")

    fingerprint = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    methods = {
        "bm25": report["bm25"],
    }

    if "ma_rank" in report:
        methods["native_graph"] = report["ma_rank"]

    if "cached_ma_rank" in report:
        methods["cached_graph"] = report["cached_ma_rank"]

    registered = []

    for method, metrics in methods.items():
        existing = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=(
                f"tags.report_sha256 = '{fingerprint}' "
                f"AND tags.method = '{method}'"
            ),
            max_results=1,
        )

        if existing:
            registered.append({
                "method": method,
                "split": report["split"],
                "run_id": existing[0].info.run_id,
                "status": "already_registered",
            })
            continue

        name = (
            f"{method}-{report['split']}-"
            f"{report['queries_evaluated']}-queries"
        )

        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=name,
        ) as run:

            mlflow.log_params({
                "method": method,
                "evaluation_split": report["split"],
                "seed": report["seed"],
                "corpus_size": report["corpus_size"],
                "queries_evaluated": report["queries_evaluated"],
                "top_k": 10,
                "synthetic": True,
                "report_name": path.name,
            })

            mlflow.set_tags({
                "project": "MA-Rank V2",
                "method": method,
                "report_sha256": fingerprint,
                "data_type": "synthetic",
                "tracking_mode": "recorded_benchmark_import",
            })

            mlflow.log_metrics({
                key: float(value)
                for key, value in metrics.items()
                if isinstance(value, (int, float))
            })

            mlflow.log_metric(
                "oracle_precision_ceiling",
                report["mean_oracle_precision_ceiling"],
            )

            if method == "cached_graph":
                mlflow.log_metric(
                    "startup_seconds",
                    report["cached_graph_startup_seconds"],
                )

                mlflow.log_metric(
                    "matrix_memory_mb",
                    report["cached_matrix_memory_mb"],
                )

                mlflow.log_metric(
                    "median_speedup",
                    report["median_speedup"],
                )

            if method != "bm25":
                mlflow.log_metric(
                    "latency_reduction_percent",
                    report["median_latency_reduction_percent"],
                )

            mlflow.log_artifact(
                str(path),
                artifact_path="benchmark",
            )

            mlflow.log_dict(
                {
                    "relevance_definition": report["relevance_definition"],
                    "synthetic": True,
                    "method": method,
                    "split": report["split"],
                },
                "benchmark/evaluation_metadata.json",
            )

            registered.append({
                "method": method,
                "split": report["split"],
                "run_id": run.info.run_id,
                "status": "registered",
            })

    return registered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tracking-uri",
        default="sqlite:///mlflow.db",
    )
    parser.add_argument(
        "--experiment",
        default="MA-Rank-V2-Retrieval-Benchmark",
    )
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)

    experiment = mlflow.set_experiment(args.experiment)
    client = MlflowClient()

    records = []

    for filename in REPORTS:
        records.extend(
            register_report(
                filename,
                experiment.experiment_id,
                client,
            )
        )

    summary = {
        "experiment": args.experiment,
        "experiment_id": experiment.experiment_id,
        "tracking_uri": args.tracking_uri,
        "benchmark_runs": len(records),
        "runs": records,
    }

    path = Path("reports/v2_mlflow_tracking.json")

    path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
