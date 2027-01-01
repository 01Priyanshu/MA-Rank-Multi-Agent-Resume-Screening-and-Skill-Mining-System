import json
import os
from pathlib import Path

import pytest

from ma_rank_v2.generate_data import generate_dataset, sha256


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


DATASETS = ["sample"]

if os.getenv("MA_RANK_DATA_DIR"):
    DATASETS.append("full")


@pytest.fixture(scope="module", params=DATASETS)
def dataset(request, tmp_path_factory):
    if request.param == "full":
        path = Path(os.environ["MA_RANK_DATA_DIR"])
        report = json.loads(
            Path("reports/v2_data_generation.json").read_text(
                encoding="utf-8"
            )
        )
    else:
        path = tmp_path_factory.mktemp("dataset")
        report = generate_dataset(240, 160, 42, path)

    return {
        "path": path,
        "report": report,
        "resumes": read_jsonl(path / "resumes.jsonl"),
        "jobs": read_jsonl(path / "jobs.jsonl"),
        "resume_truth": read_jsonl(path / "resume_truth.jsonl"),
        "job_truth": read_jsonl(path / "job_truth.jsonl"),
        "ontology": json.loads(
            (path / "ontology.json").read_text(encoding="utf-8")
        ),
    }


def test_resume_count(dataset):
    assert len(dataset["resumes"]) == dataset["report"]["resumes"]


def test_job_count(dataset):
    assert len(dataset["jobs"]) == dataset["report"]["jobs"]


def test_unique_resume_ids(dataset):
    ids = [r["resume_id"] for r in dataset["resumes"]]
    assert len(ids) == len(set(ids))


def test_unique_job_ids(dataset):
    ids = [j["job_id"] for j in dataset["jobs"]]
    assert len(ids) == len(set(ids))


def test_synthetic_documents(dataset):
    assert all(
        document["synthetic"] is True
        for document in dataset["resumes"] + dataset["jobs"]
    )


def test_resume_truth_alignment(dataset):
    assert {r["resume_id"] for r in dataset["resumes"]} == {
        r["resume_id"] for r in dataset["resume_truth"]
    }


def test_job_truth_alignment(dataset):
    assert {j["job_id"] for j in dataset["jobs"]} == {
        j["job_id"] for j in dataset["job_truth"]
    }


def test_unique_evidence_ids(dataset):
    ids = [
        passage["evidence_id"]
        for resume in dataset["resumes"]
        for passage in resume["passages"]
    ]
    assert len(ids) == len(set(ids))
    assert len(ids) == dataset["report"]["evidence_passages"]


def test_evidence_references(dataset):
    evidence = {
        resume["resume_id"]: {
            passage["evidence_id"] for passage in resume["passages"]
        }
        for resume in dataset["resumes"]
    }

    for resume in dataset["resume_truth"]:
        assert {
            fact["evidence_id"] for fact in resume["skills"]
        } == evidence[resume["resume_id"]]


def test_valid_resume_skills(dataset):
    skills = set(dataset["ontology"]["skills"])

    for resume in dataset["resume_truth"]:
        observed = [fact["skill"] for fact in resume["skills"]]
        assert set(observed) <= skills
        assert len(observed) == len(set(observed))


def test_valid_job_skills(dataset):
    skills = set(dataset["ontology"]["skills"])

    for job in dataset["job_truth"]:
        required = set(job["required"])
        preferred = set(job["preferred"])
        assert required <= skills
        assert preferred <= skills
        assert required.isdisjoint(preferred)


def test_experience_bounds(dataset):
    for resume in dataset["resume_truth"]:
        for fact in resume["skills"]:
            if fact["status"] == "demonstrated":
                assert 3 <= fact["months"] <= 60
            else:
                assert fact["months"] == 0


def test_valid_evidence_status(dataset):
    statuses = {"demonstrated", "learning", "negated"}

    for resume in dataset["resume_truth"]:
        assert all(
            fact["status"] in statuses
            for fact in resume["skills"]
        )


def test_job_requirements(dataset):
    for job in dataset["job_truth"]:
        assert 3 <= len(job["required"]) <= 4
        assert len(job["preferred"]) == 2
        assert all(
            months in {6, 12, 18, 24}
            for months in job["required"].values()
        )


def test_job_split_validity(dataset):
    splits = {job["split"] for job in dataset["job_truth"]}
    assert splits == {"train", "validation", "test"}


def test_no_requirement_signature_leakage(dataset):
    titles = {
        job["job_id"]: job["title"]
        for job in dataset["jobs"]
    }

    signatures = {}

    for job in dataset["job_truth"]:
        signature = json.dumps(
            [
                titles[job["job_id"]],
                job["required"],
                job["preferred"],
            ],
            sort_keys=True,
        )

        if signature in signatures:
            assert signatures[signature] == job["split"]
        else:
            signatures[signature] = job["split"]


def test_ground_truth_separation(dataset):
    for resume in dataset["resumes"]:
        assert "skills" not in resume
        assert "status" not in resume
        assert "months" not in resume

    for job in dataset["jobs"]:
        assert "required" not in job
        assert "preferred" not in job
        assert "split" not in job


def test_file_integrity(dataset):
    for filename, expected in dataset["report"]["sha256"].items():
        assert sha256(dataset["path"] / filename) == expected


def test_deterministic_generation(tmp_path):
    first = generate_dataset(30, 20, 42, tmp_path / "first")
    second = generate_dataset(30, 20, 42, tmp_path / "second")

    assert first == second


def test_different_seed(tmp_path):
    first = generate_dataset(30, 20, 42, tmp_path / "first")
    second = generate_dataset(30, 20, 99, tmp_path / "second")

    assert first["sha256"]["resumes.jsonl"] != (
        second["sha256"]["resumes.jsonl"]
    )


@pytest.mark.parametrize(
    "resumes,jobs",
    [(0, 10), (10, 0), (-1, 10), (10, -1)],
)
def test_invalid_dataset_sizes(resumes, jobs, tmp_path):
    with pytest.raises(ValueError):
        generate_dataset(resumes, jobs, 42, tmp_path)
