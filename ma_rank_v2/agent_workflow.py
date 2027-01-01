"""LangGraph orchestration for explainable synthetic retrieval."""

import argparse
import json
import os
import re
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from neo4j import GraphDatabase

from ma_rank_v2.cached_ranking import CachedGraphRanker
from ma_rank_v2.graph_ranking import get_job_profile, rank_candidates


class WorkflowState(TypedDict, total=False):
    job_id: str
    mode: str
    top_k: int
    profile: dict
    ranking: dict
    source_evidence: dict
    verified_results: list
    explanations: list
    trace: list


SOURCE_QUERY = """
UNWIND $resume_ids AS resume_id
MATCH (r:Resume {id: resume_id})
MATCH (r)-[:HAS_EVIDENCE]->(e:Evidence)-[:MENTIONS]->(s:Skill)
RETURN r.id AS resume_id,
       e.id AS evidence_id,
       s.name AS skill,
       e.text AS text,
       e.status AS status,
       e.months AS months,
       e.start AS start,
       e.end AS end,
       e.matched_text AS matched_text
ORDER BY resume_id, evidence_id
"""


def fetch_source_evidence(driver, resume_ids):
    grouped = {
        resume_id: {} for resume_id in resume_ids
    }

    with driver.session(database="neo4j") as session:
        for record in session.run(
            SOURCE_QUERY,
            resume_ids=resume_ids,
        ):
            source = dict(record)
            resume_id = source["resume_id"]
            evidence_id = source["evidence_id"]

            if evidence_id in grouped[resume_id]:
                raise ValueError("Duplicate source evidence.")

            grouped[resume_id][evidence_id] = source

    return grouped


def validate_source(source):
    text = source["text"]
    start = source["start"]
    end = source["end"]

    if not 0 <= start < end <= len(text):
        raise ValueError("Invalid citation boundaries.")

    if text[start:end] != source["matched_text"]:
        raise ValueError("Citation text mismatch.")


def verify_candidate(candidate, profile, sources):
    resume_id = candidate["resume_id"]

    demonstrated = {}

    for evidence in sources.values():
        validate_source(evidence)

        if evidence["resume_id"] != resume_id:
            raise ValueError("Evidence belongs to another resume.")

        if evidence["status"] != "demonstrated":
            continue

        skill = evidence["skill"]

        if (
            skill not in demonstrated
            or evidence["months"] > demonstrated[skill]["months"]
        ):
            demonstrated[skill] = evidence

    matched = []
    missing = []

    for skill, minimum in profile["required"].items():
        source = demonstrated.get(skill)
        actual = source["months"] if source else 0

        if actual >= minimum:
            matched.append({
                "skill": skill,
                "required_months": minimum,
                "actual_months": actual,
                "evidence_id": source["evidence_id"],
                "source_text": source["text"],
            })
        else:
            missing.append({
                "skill": skill,
                "required_months": minimum,
                "actual_months": actual,
            })

    reported_matches = {
        item["skill"]: (
            item["actual_months"],
            item["required_months"],
            item["evidence_id"],
        )
        for item in candidate["matched_requirements"]
    }

    verified_matches = {
        item["skill"]: (
            item["actual_months"],
            item["required_months"],
            item["evidence_id"],
        )
        for item in matched
    }

    if reported_matches != verified_matches:
        raise ValueError("Ranked requirement evidence failed verification.")

    if candidate["all_requirements_met"] != (not missing):
        raise ValueError("Qualification status mismatch.")

    preferred = []

    for skill in profile["preferred"]:
        source = demonstrated.get(skill)

        if source:
            preferred.append({
                "skill": skill,
                "actual_months": source["months"],
                "evidence_id": source["evidence_id"],
                "source_text": source["text"],
            })

    if set(candidate["preferred_matches"]) != {
        item["skill"] for item in preferred
    }:
        raise ValueError("Preferred skill verification failed.")

    return {
        "resume_id": resume_id,
        "rank": candidate["rank"],
        "score": candidate["score"],
        "required_count": len(profile["required"]),
        "all_requirements_met": not missing,
        "verified_requirements": matched,
        "missing_requirements": missing,
        "verified_preferred_skills": preferred,
        "citation_count": len(matched) + len(preferred),
        "verification_status": "passed",
    }


def generate_explanation(candidate):
    matched = candidate["verified_requirements"]
    missing = candidate["missing_requirements"]
    preferred = candidate["verified_preferred_skills"]

    summary = (
        f"{candidate['resume_id']} demonstrates "
        f"{len(matched)} of {candidate['required_count']} "
        "required synthetic qualifications."
    )

    statements = [
        (
            f"{item['skill']}: "
            f"{item['actual_months']} months demonstrated; "
            f"{item['required_months']} months required. "
            f"[{item['evidence_id']}]"
        )
        for item in matched
    ]

    statements.extend(
        (
            f"Preferred skill {item['skill']}: "
            f"{item['actual_months']} months demonstrated. "
            f"[{item['evidence_id']}]"
        )
        for item in preferred
    )

    limitations = [
        (
            f"{item['skill']}: verified experience falls below "
            f"the {item['required_months']}-month threshold."
        )
        for item in missing
    ]

    return {
        "resume_id": candidate["resume_id"],
        "rank": candidate["rank"],
        "score": candidate["score"],
        "summary": summary,
        "grounded_statements": statements,
        "limitations": limitations,
        "citations": [
            {
                "evidence_id": item["evidence_id"],
                "source_text": item["source_text"],
            }
            for item in matched + preferred
        ],
        "generation_mode": "deterministic_grounded",
    }


def build_workflow(driver, cached_ranker=None):

    def job_analysis(state):
        job_id = state["job_id"]
        mode = state.get("mode", "cached")
        top_k = state.get("top_k", 10)

        if re.fullmatch(r"JOB-\d{6}", job_id) is None:
            raise ValueError("Invalid synthetic job identifier.")

        if mode not in {"cached", "native"}:
            raise ValueError("Invalid retrieval mode.")

        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")

        profile = get_job_profile(driver, job_id)

        return {
            "profile": {
                key: value
                for key, value in profile.items()
                if key != "embedding"
            },
            "mode": mode,
            "top_k": top_k,
            "trace": ["job_analysis"],
        }

    def retrieval(state):
        if state["mode"] == "cached":
            if cached_ranker is None:
                raise RuntimeError("Cached graph projection unavailable.")

            ranking = cached_ranker.rank(
                state["job_id"],
                top_k=state["top_k"],
            )
        else:
            ranking = rank_candidates(
                driver,
                state["job_id"],
                top_k=state["top_k"],
            )

        return {
            "ranking": ranking,
            "trace": state["trace"] + ["retrieval"],
        }

    def evidence_retrieval(state):
        resume_ids = [
            item["resume_id"]
            for item in state["ranking"]["top_results"]
        ]

        return {
            "source_evidence": fetch_source_evidence(
                driver,
                resume_ids,
            ),
            "trace": state["trace"] + ["evidence_retrieval"],
        }

    def verification(state):
        verified = [
            verify_candidate(
                candidate,
                state["profile"],
                state["source_evidence"][candidate["resume_id"]],
            )
            for candidate in state["ranking"]["top_results"]
        ]

        return {
            "verified_results": verified,
            "trace": state["trace"] + ["verification"],
        }

    def explanation(state):
        return {
            "explanations": [
                generate_explanation(candidate)
                for candidate in state["verified_results"]
            ],
            "trace": state["trace"] + ["explanation"],
        }

    graph = StateGraph(WorkflowState)

    graph.add_node("job_analysis", job_analysis)
    graph.add_node("retrieval", retrieval)
    graph.add_node("evidence_retrieval", evidence_retrieval)
    graph.add_node("verification", verification)
    graph.add_node("explanation", explanation)

    graph.add_edge(START, "job_analysis")
    graph.add_edge("job_analysis", "retrieval")
    graph.add_edge("retrieval", "evidence_retrieval")
    graph.add_edge("evidence_retrieval", "verification")
    graph.add_edge("verification", "explanation")
    graph.add_edge("explanation", END)

    return graph.compile()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", default="JOB-000001")
    parser.add_argument(
        "--mode",
        choices=["cached", "native"],
        default="cached",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--report",
        default="reports/v2_agent_workflow.json",
    )
    args = parser.parse_args()

    with GraphDatabase.driver(
        "bolt://127.0.0.1:7688",
        auth=("neo4j", os.environ["MA_RANK_NEO4J_PASSWORD"]),
    ) as driver:
        driver.verify_connectivity()

        cached = (
            CachedGraphRanker(driver)
            if args.mode == "cached" else None
        )

        workflow = build_workflow(driver, cached)

        started = perf_counter()

        result = workflow.invoke({
            "job_id": args.job_id,
            "mode": args.mode,
            "top_k": args.top_k,
        })

        report = {
            "synthetic": True,
            "framework": "LangGraph",
            "retrieval_mode": args.mode,
            "job": result["profile"],
            "agent_trace": result["trace"],
            "verified_candidates": len(result["verified_results"]),
            "verified_citations": sum(
                item["citation_count"]
                for item in result["verified_results"]
            ),
            "workflow_latency_ms": round(
                (perf_counter() - started) * 1000,
                3,
            ),
            "explanations": result["explanations"],
        }

    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
