import json

import pytest

from ma_rank_v2.evaluate_extraction import evaluate_extraction
from ma_rank_v2.generate_data import ALIASES, DOMAINS, generate_dataset
from ma_rank_v2.skill_extraction import SkillExtractor, process_dataset


@pytest.fixture
def extractor():
    return SkillExtractor({
        "skills": sorted({
            skill for skills in DOMAINS.values() for skill in skills
        }),
        "aliases": ALIASES,
    })


@pytest.mark.parametrize(
    "surface,expected",
    [
        ("sklearn", "Scikit-learn"),
        ("Postgres", "PostgreSQL"),
        ("Spark", "Apache Spark"),
        ("Kafka", "Apache Kafka"),
        ("Natural Language Processing", "NLP"),
        ("Retrieval Augmented Generation", "RAG"),
        ("Amazon Web Services", "AWS"),
        ("Microsoft Azure", "Azure"),
        ("JS", "JavaScript"),
        ("TS", "TypeScript"),
        ("PowerBI", "Power BI"),
        ("Extract Transform Load", "ETL"),
        ("ML", "Machine Learning"),
        ("python", "Python"),
    ],
)
def test_skill_normalization(extractor, surface, expected):
    assert extractor.normalize(surface) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("PostgreSQL", ["PostgreSQL"]),
        ("Pythonic", []),
        ("SQLAlchemy", []),
        ("Machine Learning", ["Machine Learning"]),
        ("Next.js", ["Next.js"]),
        ("HTML and CSS", ["HTML", "CSS"]),
    ],
)
def test_boundary_aware_matching(extractor, text, expected):
    assert [
        item["skill"] for item in extractor.find_skills(text)
    ] == expected


@pytest.mark.parametrize(
    "text,status,months",
    [
        (
            "Implemented a synthetic project using Python over 24 months.",
            "demonstrated", 24,
        ),
        (
            "Applied sklearn in simulated technical work for 12 months.",
            "demonstrated", 12,
        ),
        (
            "Maintained experimental workflows with SQL for 36 months.",
            "demonstrated", 36,
        ),
        (
            "Completed 18 months of practical simulation using Spark.",
            "demonstrated", 18,
        ),
        (
            "Currently learning AWS; no practical experience.",
            "learning", 0,
        ),
        (
            "No practical experience with Neo4j.",
            "negated", 0,
        ),
    ],
)
def test_evidence_extraction(extractor, text, status, months):
    result = extractor.extract_passage({
        "evidence_id": "TEST-E01",
        "text": text,
    })

    assert result["status"] == status
    assert result["months"] == months
    assert result["evidence_id"] == "TEST-E01"
    assert text[result["start"]:result["end"]] == result["matched_text"]


@pytest.mark.parametrize(
    "text",
    [
        "Unknown technology for 12 months.",
        "Used Python and SQL for 12 months.",
        "Used Python without a duration.",
        "Used Python for 100 months.",
    ],
)
def test_invalid_evidence(extractor, text):
    with pytest.raises(ValueError):
        extractor.extract_passage({
            "evidence_id": "TEST-E01",
            "text": text,
        })


def test_unknown_skill(extractor):
    assert extractor.normalize("UnknownSkill123") is None


def test_job_extraction(extractor):
    document = {
        "job_id": "TEST-J01",
        "title": "Data Science",
        "synthetic": True,
        "text": (
            "Synthetic Data Science research position. "
            "Python: minimum 12 months of practical experience. "
            "sklearn: minimum 18 months of practical experience. "
            "Preferred skills: Pandas, NumPy."
        ),
    }

    result = extractor.extract_job(document)

    assert result["required"] == {
        "Python": 12,
        "Scikit-learn": 18,
    }
    assert result["preferred"] == ["NumPy", "Pandas"]


@pytest.mark.parametrize("document_type", ["resume", "job"])
def test_non_synthetic_rejection(extractor, document_type):
    method = getattr(extractor, f"extract_{document_type}")

    with pytest.raises(ValueError):
        method({"synthetic": False})


def test_end_to_end_extraction(tmp_path):
    generate_dataset(100, 80, 42, tmp_path)
    process_dataset(tmp_path)

    result = evaluate_extraction(tmp_path)

    assert result["evidence_precision"] == 1.0
    assert result["evidence_recall"] == 1.0
    assert result["citation_validity"] == 1.0
    assert result["job_extraction_accuracy"] == 1.0


def test_evaluation_detects_corruption(tmp_path):
    generate_dataset(20, 20, 42, tmp_path)
    process_dataset(tmp_path)

    path = tmp_path / "resumes_extracted.jsonl"
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]

    records[0]["evidence"][0]["skill"] = "Incorrect Skill"
    records[0]["evidence"][0]["start"] = -1

    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )

    result = evaluate_extraction(tmp_path)

    assert result["evidence_f1"] < 1.0
    assert result["citation_validity"] < 1.0
