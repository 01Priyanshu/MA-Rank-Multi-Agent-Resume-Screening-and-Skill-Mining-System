"""Evaluate extraction against isolated synthetic ground truth."""

import argparse
import json
from pathlib import Path


def read_records(path, key):
    records = {}

    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            identifier = record[key]

            if identifier in records:
                raise ValueError(f"Duplicate identifier: {identifier}")

            records[identifier] = record

    return records


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def evaluate_extraction(data_dir):
    data_dir = Path(data_dir)

    source_resumes = read_records(
        data_dir / "resumes.jsonl", "resume_id"
    )
    expected_resumes = read_records(
        data_dir / "resume_truth.jsonl", "resume_id"
    )
    predicted_resumes = read_records(
        data_dir / "resumes_extracted.jsonl", "resume_id"
    )
    expected_jobs = read_records(
        data_dir / "job_truth.jsonl", "job_id"
    )
    predicted_jobs = read_records(
        data_dir / "jobs_extracted.jsonl", "job_id"
    )

    expected = {}
    predicted = {}
    source_passages = {}

    for resume_id, resume in source_resumes.items():
        for passage in resume["passages"]:
            source_passages[(resume_id, passage["evidence_id"])] = (
                passage["text"]
            )

    for resume_id, resume in expected_resumes.items():
        for fact in resume["skills"]:
            key = (resume_id, fact["evidence_id"])
            expected[key] = fact

    for resume_id, resume in predicted_resumes.items():
        for evidence in resume["evidence"]:
            key = (resume_id, evidence["evidence_id"])

            if key in predicted:
                raise ValueError(f"Duplicate extracted evidence: {key}")

            predicted[key] = evidence

    shared = expected.keys() & predicted.keys()

    correct_skills = sum(
        expected[key]["skill"] == predicted[key]["skill"]
        for key in shared
    )

    correct_status = sum(
        expected[key]["status"] == predicted[key]["status"]
        for key in shared
    )

    correct_duration = sum(
        expected[key]["months"] == predicted[key]["months"]
        for key in shared
    )

    exact_matches = sum(
        all(expected[key][field] == predicted[key][field]
            for field in ("skill", "status", "months"))
        for key in shared
    )

    valid_citations = 0

    for key, evidence in predicted.items():
        original = source_passages.get(key)

        if original is None:
            continue

        start = evidence["start"]
        end = evidence["end"]

        if (
            0 <= start < end <= len(original)
            and original == evidence["text"]
            and original[start:end] == evidence["matched_text"]
        ):
            valid_citations += 1

    job_matches = sum(
        job_id in predicted_jobs
        and expected_job["required"] == predicted_jobs[job_id]["required"]
        and sorted(expected_job["preferred"])
        == sorted(predicted_jobs[job_id]["preferred"])
        for job_id, expected_job in expected_jobs.items()
    )

    precision = ratio(exact_matches, len(predicted))
    recall = ratio(exact_matches, len(expected))
    f1 = ratio(2 * precision * recall, precision + recall)

    return {
        "synthetic_benchmark": True,
        "expected_evidence": len(expected),
        "predicted_evidence": len(predicted),
        "exact_evidence_matches": exact_matches,
        "missing_evidence": len(expected.keys() - predicted.keys()),
        "unexpected_evidence": len(predicted.keys() - expected.keys()),
        "skill_accuracy": ratio(correct_skills, len(expected)),
        "status_accuracy": ratio(correct_status, len(expected)),
        "duration_accuracy": ratio(correct_duration, len(expected)),
        "evidence_precision": precision,
        "evidence_recall": recall,
        "evidence_f1": f1,
        "valid_citations": valid_citations,
        "citation_validity": ratio(valid_citations, len(predicted)),
        "expected_jobs": len(expected_jobs),
        "predicted_jobs": len(predicted_jobs),
        "exact_job_matches": job_matches,
        "job_extraction_accuracy": ratio(
            job_matches, len(expected_jobs.keys() | predicted_jobs.keys())
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data_v2")
    parser.add_argument(
        "--report",
        default="reports/v2_extraction_evaluation.json",
    )
    args = parser.parse_args()

    report = evaluate_extraction(args.data_dir)

    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
