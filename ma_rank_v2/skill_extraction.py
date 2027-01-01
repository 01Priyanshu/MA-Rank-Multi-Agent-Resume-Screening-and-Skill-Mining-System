"""Evidence-aware skill extraction for synthetic retrieval research."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


class SkillExtractor:
    def __init__(self, ontology):
        self.lookup = {}

        for skill in ontology["skills"]:
            aliases = ontology["aliases"].get(skill, [])
            for surface in [skill, *aliases]:
                key = surface.casefold()

                if key in self.lookup and self.lookup[key] != skill:
                    raise ValueError(f"Ambiguous skill alias: {surface}")

                self.lookup[key] = skill

        alternatives = sorted(
            self.lookup, key=lambda value: (-len(value), value)
        )

        self.pattern = re.compile(
            r"(?<!\w)(?:" +
            "|".join(re.escape(value) for value in alternatives) +
            r")(?!\w)",
            re.IGNORECASE,
        )

    def normalize(self, surface):
        return self.lookup.get(surface.strip().casefold())

    def find_skills(self, text):
        return [
            {
                "skill": self.normalize(match.group()),
                "matched_text": match.group(),
                "start": match.start(),
                "end": match.end(),
            }
            for match in self.pattern.finditer(text)
        ]

    def extract_passage(self, passage):
        text = passage["text"]
        matches = self.find_skills(text)

        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one recognized skill per synthetic passage."
            )

        lowered = text.casefold()

        if lowered.startswith("currently learning "):
            status = "learning"
            months = 0

        elif lowered.startswith("no practical experience with "):
            status = "negated"
            months = 0

        else:
            duration = re.search(
                r"\b(\d+)\s+months?\b",
                text,
                re.IGNORECASE,
            )

            if duration is None:
                raise ValueError("Missing experience duration.")

            months = int(duration.group(1))

            if not 3 <= months <= 60:
                raise ValueError("Experience duration outside benchmark bounds.")

            status = "demonstrated"

        return {
            **matches[0],
            "evidence_id": passage["evidence_id"],
            "status": status,
            "months": months,
            "text": text,
        }

    def extract_resume(self, document):
        if document.get("synthetic") is not True:
            raise ValueError("Only synthetic research documents are supported.")

        evidence = [
            self.extract_passage(passage)
            for passage in document["passages"]
        ]

        return {
            "resume_id": document["resume_id"],
            "evidence": evidence,
        }

    def extract_job(self, document):
        if document.get("synthetic") is not True:
            raise ValueError("Only synthetic research documents are supported.")

        text = document["text"]

        _, separator, body = text.partition(" research position. ")

        if not separator:
            raise ValueError("Unsupported synthetic job format.")

        required_text, separator, preferred_text = body.partition(
            " Preferred skills: "
        )

        if not separator:
            raise ValueError("Missing preferred skills section.")

        required = {}

        for clause in required_text.rstrip(".").split(". "):
            match = re.fullmatch(
                r"(.+?): minimum (\d+) months? of practical experience",
                clause,
                re.IGNORECASE,
            )

            if match is None:
                raise ValueError(f"Invalid requirement: {clause}")

            skill = self.normalize(match.group(1))
            months = int(match.group(2))

            if skill is None or months <= 0 or skill in required:
                raise ValueError(f"Invalid or duplicate skill: {clause}")

            required[skill] = months

        preferred = []

        for surface in preferred_text.removesuffix(".").split(","):
            skill = self.normalize(surface)

            if skill is None or skill in preferred or skill in required:
                raise ValueError(f"Invalid preferred skill: {surface}")

            preferred.append(skill)

        return {
            "job_id": document["job_id"],
            "title": document["title"],
            "required": required,
            "preferred": sorted(preferred),
        }


def process_dataset(data_dir):
    data_dir = Path(data_dir)

    ontology = json.loads(
        (data_dir / "ontology.json").read_text(encoding="utf-8")
    )

    extractor = SkillExtractor(ontology)
    counts = Counter()
    statuses = Counter()
    observed_skills = set()

    with (
        (data_dir / "resumes.jsonl").open(encoding="utf-8") as source,
        (data_dir / "resumes_extracted.jsonl").open(
            "w", encoding="utf-8"
        ) as destination,
    ):
        for line in source:
            result = extractor.extract_resume(json.loads(line))
            destination.write(json.dumps(result) + "\n")

            counts["resumes_processed"] += 1

            for evidence in result["evidence"]:
                counts["evidence_extracted"] += 1
                statuses[evidence["status"]] += 1
                observed_skills.add(evidence["skill"])

    with (
        (data_dir / "jobs.jsonl").open(encoding="utf-8") as source,
        (data_dir / "jobs_extracted.jsonl").open(
            "w", encoding="utf-8"
        ) as destination,
    ):
        for line in source:
            result = extractor.extract_job(json.loads(line))
            destination.write(json.dumps(result) + "\n")
            counts["jobs_processed"] += 1
            counts["required_skills"] += len(result["required"])
            counts["preferred_skills"] += len(result["preferred"])

    return {
        **dict(counts),
        "unique_skills": len(observed_skills),
        "evidence_status": dict(statuses),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data_v2")
    parser.add_argument(
        "--report",
        default="reports/v2_skill_extraction.json",
    )
    args = parser.parse_args()

    report = process_dataset(args.data_dir)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
