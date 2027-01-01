"""Generate reproducible synthetic documents for retrieval research."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

DOMAINS = {
    "Data Analytics": [
        "SQL", "Python", "Excel", "Power BI", "Tableau",
        "Statistics", "Pandas", "Data Visualization",
    ],
    "Data Science": [
        "Python", "Statistics", "Scikit-learn", "Machine Learning",
        "Pandas", "NumPy", "Feature Engineering", "Model Evaluation",
    ],
    "Data Engineering": [
        "Python", "SQL", "Apache Spark", "ETL", "Airflow",
        "Snowflake", "Apache Kafka", "Data Warehousing",
    ],
    "Machine Learning Engineering": [
        "Python", "PyTorch", "TensorFlow", "Docker",
        "Kubernetes", "MLflow", "FastAPI", "Model Deployment",
    ],
    "Artificial Intelligence": [
        "Python", "LangGraph", "Neo4j", "NLP",
        "RAG", "Vector Search", "Transformers", "Knowledge Graphs",
    ],
    "Backend Engineering": [
        "Python", "Java", "FastAPI", "PostgreSQL",
        "Redis", "Docker", "REST API", "Microservices",
    ],
    "Frontend Engineering": [
        "JavaScript", "TypeScript", "React", "HTML",
        "CSS", "Next.js", "REST API", "Web Accessibility",
    ],
    "Cloud Engineering": [
        "AWS", "Azure", "Terraform", "Docker",
        "Kubernetes", "Linux", "CI/CD", "Cloud Monitoring",
    ],
    "Cybersecurity": [
        "Python", "Linux", "Network Security", "SIEM",
        "Cryptography", "Threat Detection", "IAM", "Risk Assessment",
    ],
    "Business Intelligence": [
        "SQL", "Power BI", "DAX", "Power Query",
        "Tableau", "Data Warehousing", "Excel", "Dimensional Modeling",
    ],
}

ALIASES = {
    "PostgreSQL": ["PostgreSQL", "Postgres"],
    "Scikit-learn": ["Scikit-learn", "sklearn"],
    "Apache Spark": ["Apache Spark", "Spark"],
    "Apache Kafka": ["Apache Kafka", "Kafka"],
    "NLP": ["NLP", "Natural Language Processing"],
    "RAG": ["RAG", "Retrieval Augmented Generation"],
    "AWS": ["AWS", "Amazon Web Services"],
    "Azure": ["Azure", "Microsoft Azure"],
    "JavaScript": ["JavaScript", "JS"],
    "TypeScript": ["TypeScript", "TS"],
    "Machine Learning": ["Machine Learning", "ML"],
    "ETL": ["ETL", "Extract Transform Load"],
    "Power BI": ["Power BI", "PowerBI"],
}

EVIDENCE_TEMPLATES = [
    "Implemented a synthetic project using {skill} over {months} months.",
    "Applied {skill} in simulated technical work for {months} months.",
    "Maintained experimental workflows with {skill} for {months} months.",
    "Completed {months} months of practical simulation using {skill}.",
]


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alias(skill, rng):
    return rng.choice(ALIASES.get(skill, [skill]))


def generate_resume(index, rng, all_skills):
    resume_id = f"RES-{index:06d}"
    domain = rng.choice(list(DOMAINS))
    primary = rng.sample(DOMAINS[domain], rng.randint(5, 8))

    others = sorted(set(all_skills) - set(primary))
    secondary = rng.sample(others, rng.randint(1, 4))
    skills = primary + secondary
    rng.shuffle(skills)

    passages = []
    facts = []

    for number, skill in enumerate(skills, start=1):
        evidence_id = f"{resume_id}-E{number:02d}"
        surface = alias(skill, rng)
        status = rng.choices(
            ["demonstrated", "learning", "negated"],
            weights=[80, 12, 8],
        )[0]

        months = rng.randint(3, 60) if status == "demonstrated" else 0

        if status == "demonstrated":
            text = rng.choice(EVIDENCE_TEMPLATES).format(
                skill=surface, months=months
            )
        elif status == "learning":
            text = f"Currently learning {surface}; no practical experience."
        else:
            text = f"No practical experience with {surface}."

        passages.append({
            "evidence_id": evidence_id,
            "text": text,
        })

        facts.append({
            "skill": skill,
            "months": months,
            "status": status,
            "evidence_id": evidence_id,
        })

    document = {
        "resume_id": resume_id,
        "synthetic": True,
        "passages": passages,
    }

    truth = {
        "resume_id": resume_id,
        "skills": facts,
    }

    return document, truth


def generate_job(index, rng):
    job_id = f"JOB-{index:06d}"
    domain = rng.choice(list(DOMAINS))
    required = sorted(rng.sample(DOMAINS[domain], rng.randint(3, 4)))
    remaining = sorted(set(DOMAINS[domain]) - set(required))
    preferred = sorted(rng.sample(remaining, 2))

    minimum_months = {
        skill: rng.choice([6, 12, 18, 24])
        for skill in required
    }

    requirements = [
        f"{alias(skill, rng)}: minimum {months} months of practical experience."
        for skill, months in minimum_months.items()
    ]

    preferred_text = ", ".join(alias(skill, rng) for skill in preferred)

    signature = json.dumps(
        [domain, minimum_months, preferred], sort_keys=True
    )
    bucket = int(hashlib.sha256(signature.encode()).hexdigest(), 16) % 100

    split = (
        "train" if bucket < 70
        else "validation" if bucket < 85
        else "test"
    )

    document = {
        "job_id": job_id,
        "synthetic": True,
        "title": domain,
        "text": (
            f"Synthetic {domain} research position. "
            + " ".join(requirements)
            + f" Preferred skills: {preferred_text}."
        ),
    }

    truth = {
        "job_id": job_id,
        "required": minimum_months,
        "preferred": preferred,
        "split": split,
    }

    return document, truth


def generate_dataset(resume_count, job_count, seed, output):
    if resume_count <= 0 or job_count <= 0:
        raise ValueError("Dataset sizes must be positive.")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    all_skills = sorted({
        skill for skills in DOMAINS.values() for skill in skills
    })

    resumes, resume_truth = [], []
    jobs, job_truth = [], []

    for index in range(1, resume_count + 1):
        document, truth = generate_resume(index, rng, all_skills)
        resumes.append(document)
        resume_truth.append(truth)

    for index in range(1, job_count + 1):
        document, truth = generate_job(index, rng)
        jobs.append(document)
        job_truth.append(truth)

    files = {
        "resumes.jsonl": resumes,
        "jobs.jsonl": jobs,
        "resume_truth.jsonl": resume_truth,
        "job_truth.jsonl": job_truth,
    }

    for filename, records in files.items():
        write_jsonl(output / filename, records)

    ontology = {
        "domains": DOMAINS,
        "skills": all_skills,
        "aliases": ALIASES,
    }

    (output / "ontology.json").write_text(
        json.dumps(ontology, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    report = {
        "synthetic": True,
        "seed": seed,
        "resumes": len(resumes),
        "jobs": len(jobs),
        "domains": len(DOMAINS),
        "canonical_skills": len(all_skills),
        "evidence_passages": sum(len(r["passages"]) for r in resumes),
        "evidence_status": dict(Counter(
            fact["status"]
            for resume in resume_truth
            for fact in resume["skills"]
        )),
        "job_splits": dict(Counter(j["split"] for j in job_truth)),
        "sha256": {
            name: sha256(output / name)
            for name in [*files, "ontology.json"]
        },
    }

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resumes", type=int, default=12000)
    parser.add_argument("--jobs", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data_v2")
    parser.add_argument(
        "--report",
        default="reports/v2_data_generation.json",
    )
    args = parser.parse_args()

    report = generate_dataset(
        args.resumes, args.jobs, args.seed, args.output
    )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
