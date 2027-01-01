"""FastAPI service for synthetic MA-Rank retrieval research."""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from neo4j import GraphDatabase
from pydantic import BaseModel, ConfigDict, Field

from ma_rank_v2.agent_workflow import build_workflow
from ma_rank_v2.cached_ranking import CachedGraphRanker
from ma_rank_v2.graph_ranking import rank_candidates
from ma_rank_v2.llm_graphrag import build_graphrag_workflow


class RankingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(pattern=r"^JOB-\d{6}$")

    top_k: int = Field(
        default=10,
        ge=1,
        le=20,
    )

    mode: Literal["cached", "native"] = "cached"

    explanation: Literal[
        "none",
        "verified",
        "llm",
    ] = "verified"


@asynccontextmanager
async def lifespan(app):
    started = perf_counter()

    uri = os.getenv(
        "MA_RANK_NEO4J_URI",
        "bolt://127.0.0.1:7688",
    )

    model = os.getenv(
        "MA_RANK_LLM_MODEL",
        "qwen3:4b-instruct",
    )

    with GraphDatabase.driver(
        uri,
        auth=(
            "neo4j",
            os.environ["MA_RANK_NEO4J_PASSWORD"],
        ),
    ) as driver:

        driver.verify_connectivity()

        cached = CachedGraphRanker(driver)

        app.state.driver = driver
        app.state.cached = cached

        app.state.workflow = build_workflow(
            driver,
            cached,
        )

        app.state.graphrag = build_graphrag_workflow(
            driver,
            cached,
            model,
        )

        app.state.model = model

        app.state.startup_seconds = round(
            perf_counter() - started,
            3,
        )

        yield


app = FastAPI(
    title="MA-Rank V2 Research API",
    version="2.0.0",
    description=(
        "Graph-based synthetic resume retrieval research using "
        "Neo4j, LangGraph, evidence verification and optional local GraphRAG. "
        "Not intended for real hiring decisions."
    ),
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "name": "MA-Rank V2",
        "version": "2.0.0",
        "synthetic": True,
        "documentation": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health(request: Request):
    try:
        request.app.state.driver.verify_connectivity()

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="Graph database unavailable.",
        ) from error

    cached = request.app.state.cached

    return {
        "status": "healthy",
        "synthetic": True,
        "neo4j": "connected",
        "cached_resumes": len(cached.resume_ids),
        "cached_jobs": len(cached.jobs),
        "embedding_dimensions": cached.embeddings.shape[1],
        "startup_seconds": request.app.state.startup_seconds,
        "llm_model": request.app.state.model,
    }


@app.get("/api/v2/jobs")
def list_jobs(
    request: Request,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
):
    jobs = request.app.state.cached.jobs

    identifiers = sorted(jobs)[offset:offset + limit]

    return {
        "total": len(jobs),
        "offset": offset,
        "limit": limit,
        "jobs": [
            {
                "job_id": identifier,
                "title": jobs[identifier]["title"],
            }
            for identifier in identifiers
        ],
    }


@app.get("/api/v2/jobs/{job_id}")
def job_detail(job_id: str, request: Request):
    jobs = request.app.state.cached.jobs

    if job_id not in jobs:
        raise HTTPException(
            status_code=404,
            detail="Synthetic job not found.",
        )

    job = jobs[job_id]

    return {
        "job_id": job_id,
        "synthetic": True,
        "title": job["title"],
        "required": job["required"],
        "preferred": job["preferred"],
    }


@app.post("/api/v2/rank")
def rank(body: RankingRequest, request: Request):
    state = request.app.state

    if body.job_id not in state.cached.jobs:
        raise HTTPException(
            status_code=404,
            detail="Synthetic job not found.",
        )

    if body.explanation == "llm" and body.top_k > 3:
        raise HTTPException(
            status_code=422,
            detail="LLM explanations support at most three candidates.",
        )

    started = perf_counter()

    try:
        if body.explanation == "none":
            if body.mode == "cached":
                result = state.cached.rank(
                    body.job_id,
                    top_k=body.top_k,
                )
            else:
                result = rank_candidates(
                    state.driver,
                    body.job_id,
                    top_k=body.top_k,
                )

            return {
                "synthetic": True,
                "explanation_mode": "none",
                "ranking": result,
                "request_latency_ms": round(
                    (perf_counter() - started) * 1000,
                    3,
                ),
            }

        workflow = (
            state.graphrag
            if body.explanation == "llm"
            else state.workflow
        )

        result = workflow.invoke({
            "job_id": body.job_id,
            "mode": body.mode,
            "top_k": body.top_k,
        })

        explanations = (
            result["llm_explanations"]
            if body.explanation == "llm"
            else result["explanations"]
        )

        return {
            "synthetic": True,
            "job": result["profile"],
            "retrieval_mode": body.mode,
            "explanation_mode": body.explanation,
            "agent_trace": result["trace"],
            "ranking": result["ranking"],
            "verified_candidates": len(result["verified_results"]),
            "verified_citations": sum(
                item["citation_count"]
                for item in result["verified_results"]
            ),
            "explanations": explanations,
            "request_latency_ms": round(
                (perf_counter() - started) * 1000,
                3,
            ),
        }

    except ValueError as error:
        raise HTTPException(
            status_code=409,
            detail="Ranking or evidence verification failed.",
        ) from error


@app.get("/api/v2/benchmark")
def benchmark():
    path = Path("reports/v2_cached_test.json")

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Benchmark report is unavailable.",
        )

    report = json.loads(
        path.read_text(encoding="utf-8")
    )

    return {
        key: value
        for key, value in report.items()
        if key not in ("bm25_queries", "cached_queries")
    }


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(
        Path(__file__).parent / "static" / "index.html"
    )
