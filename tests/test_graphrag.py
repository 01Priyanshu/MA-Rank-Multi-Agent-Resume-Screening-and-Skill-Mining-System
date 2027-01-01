import copy

import pytest

from ma_rank_v2.agent_workflow import (
    generate_explanation,
    validate_source,
    verify_candidate,
)
from ma_rank_v2.llm_graphrag import (
    expected_claims,
    render_verified_claims,
    validate_generated_claims,
)


@pytest.fixture
def profile():
    return {
        "required": {"Python": 12, "SQL": 6},
        "preferred": ["Docker"],
    }


def source(skill, months, evidence_id, status="demonstrated"):
    text = f"Applied {skill} for {months} months."
    start = text.index(skill)

    return {
        "resume_id": "RES-000001",
        "evidence_id": evidence_id,
        "skill": skill,
        "status": status,
        "months": months,
        "text": text,
        "start": start,
        "end": start + len(skill),
        "matched_text": skill,
    }


@pytest.fixture
def sources():
    return {
        "E01": source("Python", 24, "E01"),
        "E02": source("SQL", 0, "E02", "learning"),
        "E03": source("Docker", 18, "E03"),
    }


@pytest.fixture
def candidate():
    return {
        "resume_id": "RES-000001",
        "rank": 1,
        "score": 0.75,
        "all_requirements_met": False,
        "matched_requirements": [{
            "skill": "Python",
            "actual_months": 24,
            "required_months": 12,
            "evidence_id": "E01",
        }],
        "missing_requirements": [{
            "skill": "SQL",
            "actual_months": 0,
            "required_months": 6,
        }],
        "preferred_matches": ["Docker"],
    }


@pytest.fixture
def verified(candidate, profile, sources):
    return verify_candidate(candidate, profile, sources)


@pytest.fixture
def model_output(verified):
    return {
        "resume_id": verified["resume_id"],
        "claims": [
            {
                key: value
                for key, value in item.items()
                if key != "source_text"
            }
            for item in expected_claims(verified).values()
        ],
    }


def test_valid_source(sources):
    validate_source(sources["E01"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("start", -1),
        ("end", 99999),
        ("matched_text", "Invented Skill"),
    ],
)
def test_invalid_source_citations(sources, field, value):
    sources["E01"][field] = value

    with pytest.raises(ValueError):
        validate_source(sources["E01"])


def test_verified_qualification_count(verified):
    assert len(verified["verified_requirements"]) == 1
    assert len(verified["missing_requirements"]) == 1
    assert verified["citation_count"] == 2


def test_learning_not_counted_as_experience(verified):
    assert not verified["all_requirements_met"]
    assert verified["missing_requirements"][0]["skill"] == "SQL"


def test_cross_resume_evidence(candidate, profile, sources):
    sources["E01"]["resume_id"] = "RES-000002"

    with pytest.raises(ValueError):
        verify_candidate(candidate, profile, sources)


def test_fabricated_ranked_experience(candidate, profile, sources):
    candidate["matched_requirements"][0]["actual_months"] = 60

    with pytest.raises(ValueError):
        verify_candidate(candidate, profile, sources)


def test_fabricated_ranked_citation(candidate, profile, sources):
    candidate["matched_requirements"][0]["evidence_id"] = "E999"

    with pytest.raises(ValueError):
        verify_candidate(candidate, profile, sources)


def test_incorrect_qualification_status(candidate, profile, sources):
    candidate["all_requirements_met"] = True

    with pytest.raises(ValueError):
        verify_candidate(candidate, profile, sources)


def test_incorrect_preferred_skill(candidate, profile, sources):
    candidate["preferred_matches"] = ["Kubernetes"]

    with pytest.raises(ValueError):
        verify_candidate(candidate, profile, sources)


def test_deterministic_explanation(verified):
    result = generate_explanation(verified)

    assert result["generation_mode"] == "deterministic_grounded"
    assert len(result["citations"]) == 2
    assert len(result["limitations"]) == 1


def test_valid_llm_claims(verified, model_output):
    claims = validate_generated_claims(
        verified, model_output
    )

    assert len(claims) == 2


def test_claim_reordering_allowed(verified, model_output):
    model_output["claims"].reverse()

    claims = validate_generated_claims(
        verified, model_output
    )

    assert len(claims) == 2


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_candidate",
        "fabricated_id",
        "changed_months",
        "changed_skill",
        "changed_kind",
        "duplicate_claim",
        "omitted_claim",
        "unexpected_field",
        "invalid_document",
        "invalid_claims",
        "invalid_claim",
        "boolean_months",
        "string_months",
        "unexpected_claim_field",
    ],
)
def test_reject_invalid_llm_output(
    verified, model_output, mutation
):
    output = copy.deepcopy(model_output)

    if mutation == "wrong_candidate":
        output["resume_id"] = "RES-000002"

    elif mutation == "fabricated_id":
        output["claims"][0]["evidence_id"] = "E999"

    elif mutation == "changed_months":
        output["claims"][0]["months"] = 60

    elif mutation == "changed_skill":
        output["claims"][0]["skill"] = "Java"

    elif mutation == "changed_kind":
        output["claims"][0]["kind"] = "preferred"

    elif mutation == "duplicate_claim":
        output["claims"].append(output["claims"][0])

    elif mutation == "omitted_claim":
        output["claims"].pop()

    elif mutation == "unexpected_field":
        output["recommendation"] = "Approve candidate"

    elif mutation == "invalid_document":
        output = "invalid"

    elif mutation == "invalid_claims":
        output["claims"] = "invalid"

    elif mutation == "invalid_claim":
        output["claims"][0] = "invalid"

    elif mutation == "boolean_months":
        output["claims"][0]["months"] = True

    elif mutation == "string_months":
        output["claims"][0]["months"] = "24"

    elif mutation == "unexpected_claim_field":
        output["claims"][0]["extra"] = "unsupported"

    with pytest.raises((ValueError, TypeError)):
        validate_generated_claims(verified, output)


def test_verified_claim_rendering(verified, model_output):
    claims = validate_generated_claims(
        verified, model_output
    )

    result = render_verified_claims(verified, claims)

    assert result["generation_mode"] == "llm_structured_verified"
    assert result["model_claims_verified"] == 2
    assert all(
        "[" in statement
        for statement in result["grounded_statements"]
    )
    assert len(result["limitations"]) == 1
