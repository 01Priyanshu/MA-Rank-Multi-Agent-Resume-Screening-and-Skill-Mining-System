# MA-Rank | Multi-Agent Resume Screening & Skill Mining System

An explainable AI retrieval research system combining knowledge graphs,
graph-derived embeddings, semantic vector search, multi-agent orchestration,
evidence verification, and reproducible ranking evaluation.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-5.26-018BFF?logo=neo4j&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Local_Validation-193_Passed-success)

**V2 Developer:** Priyanshu Patra

**Research scope:** Synthetic data and controlled information retrieval experiments.
This system is not intended for real-world hiring decisions.

---

## Overview

MA-Rank investigates how structured skill evidence, graph relationships and
semantic retrieval can improve candidate-document ranking compared with
traditional lexical information retrieval.

Version 2 introduces a reproducible synthetic research corpus, a Neo4j
knowledge graph, independently evaluated skill extraction, graph-derived
embeddings, native vector indexing, dual-path retrieval, cached graph
projections, LangGraph orchestration and verified local LLM explanations.

The original Arizona State University academic team project is preserved
in [README.legacy.md](README.legacy.md), including its original contributors
and implementation. V2 is an independent extension by Priyanshu Patra.

---

## Application Preview

![MA-Rank Dashboard](docs/screenshots/ma-rank-dashboard.png)

The FastAPI-hosted dashboard supports synthetic job selection, native
graph retrieval, cached retrieval, verified source citations and optional
local LLM explanations.

![Evidence Verification](docs/screenshots/evidence-verification.png)

---

## Benchmark Results

### Held-out synthetic ranking evaluation

| Metric | BM25 | Cached MA-Rank V2 |
|---|---:|---:|
| Precision@10 | 13.94% | **100.00%** |
| nDCG@10 | 0.0961 | **1.0000** |
| Recall@10 | 1.07% | **9.30%** |
| Median latency | 3.295 ms | **0.463 ms** |
| P95 latency | 3.942 ms | **0.675 ms** |
| Mean latency | 3.370 ms | **0.492 ms** |

- **Evaluation corpus:** 12,000 synthetic resumes.
- **Held-out queries:** All 914 test job descriptions.
- **Median retrieval latency reduction:** 85.95%.
- **Median retrieval speedup:** 7.12x.
- **Cached graph initialization:** 3.30 seconds.
- **Numerical matrix storage:** 2.84 MB, excluding textual evidence,
  Python objects and runtime overhead.

These measurements were recorded on a local Windows development machine
using Python 3.12 and a populated Neo4j database.

### Evaluation methodology

The benchmark uses a fixed random seed and separate training, validation
and test job groups. Identical requirement signatures are assigned to the
same split.

Binary relevance requires all specified synthetic skills to meet their
minimum experience thresholds. Graded relevance additionally rewards
demonstrated preferred skills.

The BM25 baseline uses an indexed sparse representation of the raw
synthetic resume text. Both methods are warmed before measurement and
evaluated on the same queries.

The cached ranking implementation uses the same qualification criteria
as the synthetic relevance rubric. Its strong benchmark performance
therefore demonstrates correctness under a controlled retrieval
experiment, not generalization to real candidates.

The reported latency improvement measures warmed ranking queries.
Graph initialization, API overhead and LLM inference are excluded.

The native Neo4j graph retrieval mode remains available separately.
On 30 validation queries, it achieved 100% Precision@10 with a median
latency of 120.56 ms before cached projection optimization.

### MLflow experiment tracking

![MLflow Benchmark Comparison](docs/screenshots/mlflow-benchmark-comparison.png)

Six experiment runs were recorded:

- BM25 and native graph retrieval on validation queries.
- BM25 and cached graph retrieval on validation queries.
- BM25 and cached graph retrieval on all held-out test queries.

Measured metrics, experiment parameters, report fingerprints and benchmark
artifacts are registered in a local MLflow tracking database.

---

## Dataset and Knowledge Graph

| Component | Scale |
|---|---:|
| Synthetic resumes | 12,000 |
| Synthetic jobs | 6,000 |
| Technical domains | 10 |
| Canonical skills | 60 |
| Extracted evidence passages | 108,143 |
| Graph domain nodes | 126,203 |
| Graph relationships | 250,998 |
| Weighted skill co-occurrence edges | 1,770 |
| Skill embeddings | 60 |
| Resume embeddings | 12,000 |
| Job embeddings | 6,000 |
| Embedding dimensions | 32 |

### Job query splits

| Split | Queries |
|---|---:|
| Training | 4,197 |
| Validation | 889 |
| Test | 914 |

The corpus is generated deterministically using seed 42. No real candidate
identities or private recruitment records are needed by the V2 workflow.

Ground-truth files are maintained separately from the documents consumed
by the extraction and retrieval pipelines.

---

## System Architecture

```mermaid
flowchart TD
    A[Synthetic document generation] --> B[Evidence-aware NLP]
    B --> C[Neo4j knowledge graph]
    C --> D[Random-walk graph embeddings]
    D --> E[Native Neo4j HNSW vector index]
    C --> F[Graph requirement traversal]
    E --> G[Dual-path retrieval and reranking]
    F --> G
    C --> H[Cached graph projection]
    D --> H
    G --> I[LangGraph workflow]
    H --> I
    I --> J[Source evidence retrieval]
    J --> K[Independent verification]
    K --> L[Deterministic explanation]
    K --> M[Optional Qwen3 structured generation]
    M --> N[LLM claim verification]
    N --> L
    L --> O[FastAPI and research dashboard]
    G --> P[Comparative evaluation]
    H --> P
    P --> Q[MLflow experiment tracking]
```

### 1. Evidence-aware NLP

The rule-based extraction engine converts synthetic passages into
structured evidence containing:

- Canonical skill names and normalized aliases.
- Experience duration.
- Demonstrated, learning or negated skill status.
- Unique source identifiers.
- Exact source-text boundaries.

All 108,143 evidence passages and 6,000 job descriptions matched their
synthetic ground-truth records. Evidence extraction F1 and citation
validity were both 1.0 on these controlled templates.

### 2. Neo4j Knowledge Graph

The graph contains Resume, Job, Skill and Evidence domain nodes.

Relationships include:

- HAS_EVIDENCE
- MENTIONS
- REQUIRES
- PREFERS
- CO_OCCURS

Weighted co-occurrence relationships are learned from demonstrated skill
evidence. Negated and learning-only mentions do not contribute to
co-occurrence learning.

Ingestion supports batched transactions, uniqueness constraints,
dataset fingerprints and repeatable MERGE operations.

A second ingestion preserved identical graph node and relationship counts.

### 3. Graph-Derived Embeddings

The embedding pipeline applies:

1. Symmetric weighted adjacency construction.
2. Lazy random-walk diffusion.
3. Positive pointwise mutual information (PPMI).
4. Singular value decomposition (SVD).
5. Vector normalization.
6. Weighted skill-vector pooling for resumes and jobs.

The resulting 18,060 vectors are stored in Neo4j.

The implementation computes custom embeddings from Neo4j graph
relationships rather than using a prebuilt graph embedding model.

### 4. Native Vector Search and Graph Reranking

The native retrieval mode combines:

- Neo4j HNSW cosine vector search.
- Graph traversal over required skills and experience thresholds.
- Candidate merging and deduplication.
- Evidence-aware reranking.

An initial five-query ANN experiment returned 81% mean Recall@100
relative to exact vector search.

ANN recall measures agreement with exact vector neighbors, not candidate
ranking relevance.

### 5. Cached Graph Projection

The optimized retrieval mode initializes a read-only numerical projection
from Neo4j and performs:

- Vectorized experience filtering.
- Qualification-aware shortlisting.
- Exact cosine similarity over the shortlisted candidates.
- Final evidence-aware ranking.
- Explanation construction for selected results.

This mode does not precompute or cache ranking responses. It avoids
repeated database traversal during warmed candidate ranking and requires
reinitialization when the graph changes.

### 6. Ranking Scoring Model

The experimental ranking score combines:

| Component | Weight |
|---|---:|
| Required qualification coverage | 65% |
| Experience threshold attainment | 15% |
| Preferred skill coverage | 10% |
| Graph embedding similarity | 10% |

Required qualification coverage is prioritized before the composite score.

### 7. LangGraph Multi-Agent Orchestration

Five deterministic agents coordinate the core workflow:

1. Job Analysis Agent.
2. Retrieval and Ranking Agent.
3. Evidence Retrieval Agent.
4. Evidence Verification Agent.
5. Explanation Agent.

The optional LLM workflow adds structured model generation and independent
claim verification stages.

### 8. Verified GraphRAG

The optional local Qwen3 4B Instruct model generates structured claims
using source evidence retrieved from Neo4j.

The verification layer checks:

- Candidate identifiers.
- Evidence identifiers.
- Canonical skill names.
- Experience durations.
- Required and preferred skill classification.
- Duplicate, omitted and unsupported claims.

Final readable explanations are rendered from the validated claims.
Unsupported model responses trigger deterministic grounded fallback.

The LLM is not responsible for ranking or determining qualifications.

In the recorded local inference example, all six generated claims were
verified. Model inference took approximately 19.47 seconds and is
measured separately from retrieval latency.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python 3.12, JavaScript, HTML, CSS |
| NLP and extraction | Regular expressions, skill ontology |
| Numerical computing | NumPy, SciPy |
| Machine learning and retrieval | Scikit-learn, BM25, PPMI, SVD |
| Knowledge graph | Neo4j, Cypher |
| Vector search | Neo4j native HNSW vector index |
| AI orchestration | LangGraph |
| Local LLM | Ollama, Qwen3 4B Instruct |
| Experiment tracking | MLflow, SQLite |
| API | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest, pytest-cov, HTTPX |
| Deployment | Docker, Docker Compose |
| Code quality and automation | Ruff, GitHub Actions |

---

## Project Structure

```text
MA-Rank/
??? ma_rank/                         # Original academic implementation
??? ma_rank_v2/
?   ??? generate_data.py             # Synthetic dataset generation
?   ??? skill_extraction.py          # Evidence-aware NLP
?   ??? evaluate_extraction.py       # Extraction evaluation
?   ??? graph_ingestion.py           # Neo4j graph construction
?   ??? graph_embeddings.py          # Graph-derived representations
?   ??? vector_retrieval.py          # Native HNSW retrieval
?   ??? graph_ranking.py             # Dual-path ranking
?   ??? cached_ranking.py            # Optimized graph projection
?   ??? ranking_benchmark.py         # Native retrieval evaluation
?   ??? cached_benchmark.py          # Cached retrieval evaluation
?   ??? experiment_tracking.py       # MLflow registration
?   ??? agent_workflow.py            # LangGraph orchestration
?   ??? llm_graphrag.py              # Verified local LLM generation
?   ??? api.py                       # FastAPI service
?   ??? static/index.html            # Research dashboard
??? tests/                          # Unit and integration tests
??? reports/                        # Measured benchmark reports
??? docs/screenshots/               # Application screenshots
??? .github/workflows/v2-ci.yml       # CI pipeline
??? Dockerfile.v2
??? Dockerfile.v2.dockerignore
??? docker-compose.v2.yml            # Neo4j service
??? docker-compose.api.yml           # Application service
??? requirements-v2.txt             # Development dependencies
??? requirements-api.txt            # Runtime dependencies
??? README.legacy.md                 # Original academic project
??? README.md
```

---

## Getting Started

### Prerequisites

- Python 3.12
- Docker Desktop or Docker Engine with Compose
- Git
- Optional: Ollama with qwen3:4b-instruct

### 1. Clone the repository

```bash
git clone https://github.com/01Priyanshu/MA-Rank-Multi-Agent-Resume-Screening-and-Skill-Mining-System.git
cd MA-Rank-Multi-Agent-Resume-Screening-and-Skill-Mining-System
```

### 2. Create the Python environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-v2.txt
```

macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-v2.txt
```

### 3. Configure the local database

Windows PowerShell:

```powershell
if (-not (Test-Path .env.v2)) {
    $password = [guid]::NewGuid().ToString("N")
    "MA_RANK_NEO4J_PASSWORD=$password" |
        Set-Content .env.v2 -Encoding Ascii
}

$env:MA_RANK_NEO4J_PASSWORD = (Get-Content .env.v2 -TotalCount 1).Split("=", 2)[1]
```

macOS or Linux:

```bash
if [ ! -f .env.v2 ]; then
  printf 'MA_RANK_NEO4J_PASSWORD=%s\n' "$(openssl rand -hex 16)" > .env.v2
fi

set -a
source .env.v2
set +a
```

The local configuration file is excluded from Git.

### 4. Start Neo4j

```bash
docker compose --env-file .env.v2 -f docker-compose.v2.yml -p ma-rank-v2 up -d --wait
```

### 5. Initialize the research dataset and graph

```bash
python -m ma_rank_v2.generate_data --resumes 12000 --jobs 6000 --seed 42
python -m ma_rank_v2.skill_extraction
python -m ma_rank_v2.evaluate_extraction
python -m ma_rank_v2.graph_ingestion
python -m ma_rank_v2.graph_embeddings
python -m ma_rank_v2.vector_retrieval
```

These commands generate local data and recreate the corresponding reports.
Generated datasets are excluded from Git.

### 6. Launch the containerized API

```bash
docker compose --env-file .env.v2 -f docker-compose.v2.yml -f docker-compose.api.yml -p ma-rank-v2 up -d --build --wait
```

The graph must be initialized before starting the API.

### Local services

| Service | Address |
|---|---|
| Research dashboard | http://127.0.0.1:8002/dashboard |
| Swagger API documentation | http://127.0.0.1:8002/docs |
| API health | http://127.0.0.1:8002/health |
| Neo4j Browser | http://127.0.0.1:7475 |
| Neo4j Bolt | bolt://127.0.0.1:7688 |

The Docker services are published only on localhost.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Verify API and database connectivity |
| GET | /api/v2/jobs | Browse synthetic job profiles |
| GET | /api/v2/jobs/{job_id} | Retrieve skill requirements |
| POST | /api/v2/rank | Execute synthetic retrieval |
| GET | /api/v2/benchmark | Retrieve held-out benchmark summary |
| GET | /dashboard | Open research dashboard |
| GET | /docs | Interactive API documentation |

### Example ranking request

```json
{
  "job_id": "JOB-000001",
  "top_k": 5,
  "mode": "cached",
  "explanation": "verified"
}
```

Available retrieval modes:

- cached
- native

Available explanation modes:

- none
- verified
- llm

The LLM explanation mode is restricted to a maximum of three candidates
per request.

If the Docker container cannot access the host Ollama service, the
application uses its deterministic explanation fallback.

---

## Reproduce Experiments

### Native graph validation

```bash
python -m ma_rank_v2.ranking_benchmark --split validation --queries 30
```

### Optimized validation

```bash
python -m ma_rank_v2.cached_benchmark --split validation --queries 30 --seed 42
```

### Full held-out evaluation

```bash
python -m ma_rank_v2.cached_benchmark --split test --queries 914 --seed 42 --report reports/v2_cached_test.json
```

### MLflow tracking

```bash
python -m ma_rank_v2.experiment_tracking
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

MLflow UI: http://127.0.0.1:5001

The tracking module registers previously measured benchmark reports and
avoids duplicate runs using report fingerprints.

### Measured Reports

| Report | Description |
|---|---|
| [Dataset generation](reports/v2_data_generation.json) | Corpus sizes and checksums |
| [Extraction evaluation](reports/v2_extraction_evaluation.json) | Skill and citation accuracy |
| [Graph ingestion](reports/v2_graph_ingestion.json) | Graph reconciliation |
| [Graph reimport](reports/v2_graph_reimport.json) | Repeatable ingestion |
| [Graph embeddings](reports/v2_graph_embeddings.json) | Stored embeddings |
| [Vector retrieval](reports/v2_vector_retrieval.json) | ANN evaluation |
| [Native validation](reports/v2_validation_benchmark.json) | Initial retrieval benchmark |
| [Cached validation](reports/v2_cached_validation.json) | Optimized validation benchmark |
| [Held-out test](reports/v2_cached_test.json) | Final comparative results |
| [Agent workflow](reports/v2_agent_workflow.json) | LangGraph execution |
| [GraphRAG example](reports/v2_graphrag_example.json) | Local model verification |
| [MLflow tracking](reports/v2_mlflow_tracking.json) | Registered experiment metadata |

Re-running benchmarks may produce different latency measurements depending
on hardware, system load and software versions.

---

## Testing and Reliability

The full local validation completed successfully with:

- 193 passing test cases.
- 59% overall statement coverage.
- 94% FastAPI statement coverage.
- 83% LangGraph workflow statement coverage.
- 83% graph ranking statement coverage.
- Zero Ruff lint errors.

The total includes default regression tests, full-dataset validation and
live Neo4j integration tests.

Default test command:

```bash
python -m pytest tests/ -q
```

Full validation on Windows PowerShell:

```powershell
$env:MA_RANK_DATA_DIR = "data_v2"
$env:MA_RANK_LIVE_TESTS = "1"

ruff check ma_rank_v2/ tests/
python -m pytest tests/ -q --cov=ma_rank_v2 --cov-report=term-missing
```

Live validation requires the initialized Neo4j database.

The GitHub Actions workflow provisions an isolated Neo4j service,
regenerates synthetic data, initializes graph embeddings and executes the
unit and integration test suite.

---

## Limitations and Responsible Use

- The evaluation corpus is synthetic and uses controlled templates.
- The qualification rubric closely aligns with the ranking algorithm.
- Results do not establish real-world recruitment effectiveness.
- Skill co-occurrence does not imply real-world skill equivalence.
- Local LLM inference is significantly slower than retrieval.
- Verified claims depend on the correctness of the source data.
- Cached retrieval requires reinitialization when the graph changes.
- The service is a local research application, not a hardened
  multi-tenant production hiring system.
- Benchmark and experiment orchestration coverage can be improved.

Future research could investigate independently annotated relevance
datasets, more diverse language patterns, retrieval ablations and
broader generalization evaluation.

---

## Author

**Priyanshu Patra**

Independent V2 development, graph retrieval research, implementation,
benchmarking, evaluation, testing and application deployment.

- [GitHub](https://github.com/01Priyanshu)
- [LinkedIn](https://www.linkedin.com/in/priyanshu-patra-01gg/)
- [Portfolio](https://01priyanshu.github.io/Priyanshu-Patra/)

Original academic team contributors and project details are documented
in [README.legacy.md](README.legacy.md).

