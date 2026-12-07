# AI Incident Copilot

An AI-powered incident investigation and human approval workflow application built with Python, FastAPI, LangGraph, Ollama, ChromaDB, SQLite, and Advanced Retrieval-Augmented Generation (RAG).

## Overview

AI Incident Copilot is an AI engineering portfolio project designed to support service incident management, evidence-informed investigation, and human-reviewed operational decision-making through a REST API.

The application combines structured incident management with locally hosted language models, advanced information retrieval, and stateful workflow orchestration.

Its Advanced RAG pipeline combines semantic retrieval, BM25 keyword search, Reciprocal Rank Fusion (RRF), weighted reranking, and relevance filtering to retrieve relevant incident knowledge while reducing unnecessary evidence.

LangGraph orchestrates investigation workflows and human approval processes. SQLite-backed checkpoint storage, durable decision claims, and resume leases support workflow persistence and concurrent request coordination.

The application runs using local Ollama models without requiring paid LLM API keys.

**Important:** AI-generated findings are hypotheses, not verified diagnoses. Human verification is required before applying remediation.

## Key Features

### Incident Management

- Create, list, retrieve, update, and delete incident records.
- Validate incident details, severity, and status using Pydantic request models.
- Persist incident records in SQLite.
- Handle invalid requests and missing incidents through API error responses.

### AI-Assisted Investigation

- Generate incident investigation findings using the locally hosted Qwen 2.5 3B language model.
- Orchestrate investigation stages using LangGraph.
- Retrieve relevant incident knowledge to support evidence-informed generation.
- Distinguish evidence-supported observations from unverified root-cause hypotheses.
- Generate recommended diagnostic checks, safe remediation suggestions, and evidence gaps.
- Handle missing incident information, unavailable model services, invalid model responses, and retrieval failures.
- Support request classification and special-request routing.

### Advanced RAG

- Semantic retrieval using Ollama embeddings and ChromaDB.
- BM25 keyword retrieval for lexical relevance.
- Reciprocal Rank Fusion to combine semantic and keyword rankings.
- Semantic relevance gating to reduce unsupported retrievals.
- Weighted reranking using semantic similarity, normalized keyword scores, and normalized RRF scores.
- Relative relevance filtering to reduce unnecessary evidence.
- Configurable retrieval thresholds and candidate limits.
- Unified AdvancedRetriever interface.
- Backward compatibility with the original semantic retrieval interface.
- Integration with the LangGraph investigation workflow.

### Incident Knowledge Base

The indexed knowledge base covers six incident categories:

- Database connection incidents.
- Application performance incidents.
- Network connectivity incidents.
- Authentication incidents.
- Resource exhaustion incidents.
- Security incidents.

Knowledge documents include symptoms, possible causes, diagnostic checks, remediation suggestions, and distinctions between hypotheses and confirmed root causes.

### Human Approval Workflow

- Create approval requests for proposed incident-related actions.
- Pause LangGraph workflows for human review.
- Resume workflows from persisted checkpoints after reviewer decisions.
- Protect approval review and decision endpoints with reviewer authentication.
- Persist approval decisions and reviewer information.
- Use durable decision claims to coordinate repeated or conflicting decision requests.
- Use resume leases to coordinate concurrent workflow resumption attempts.
- Handle approval conflicts and workflow failure scenarios.

**Scope clarification:** Automatic assignment to named team leads or agents, organizational escalation policies, and comprehensive enterprise role-based authorization are not implemented.

### Reliability and Evaluation

- Structured application logging and retrieval-duration tracking.
- Automated unit, API, integration, and regression testing.
- Comparative retrieval evaluation against multiple retrieval configurations.
- Golden incident dataset and faithfulness evaluation.
- Live retrieval validation using Ollama and ChromaDB.
- Error handling and failure-recovery testing.

## System Architecture

    Client / Swagger UI
            |
            v
        FastAPI REST API
            |
            +-- Incident Management --> SQLite
            |
            +-- LangGraph Investigation Workflow
            |           |
            |           v
            |     Request Classification
            |           |
            |           v
            |     Advanced RAG Pipeline
            |           |
            |           v
            |     Retrieved Incident Evidence
            |           |
            |           v
            |     Ollama / Qwen 2.5 3B
            |           |
            |           v
            |     Investigation Findings
            |
            +-- Human Approval Workflow
                        |
                        v
                  Human Review
                        |
                        v
                  SQLite Checkpoints
                        |
                        v
                  Workflow Resumption

## Advanced RAG Architecture

    Incident Query
          |
          v
    Semantic Retrieval + BM25 Keyword Retrieval
          |
          v
    Semantic Relevance Gate
          |
          v
    Reciprocal Rank Fusion
          |
          v
    Weighted Reranking
          |
          v
    Relative Relevance Filtering
          |
          v
    Top-K Incident Evidence
          |
          v
    LangGraph Investigation / LLM Generation

### Retrieval Configuration

| Parameter | Configured Value |
|---|---:|
| Semantic distance threshold | 0.43 |
| Candidate pool size | 6 |
| Final retrieval limit | 3 |
| RRF ranking constant | 60 |
| Semantic reranking weight | 70% |
| Keyword reranking weight | 15% |
| RRF reranking weight | 15% |
| Minimum relative relevance ratio | 0.80 |

The semantic relevance gate restricts keyword-supported candidates to documents that satisfy the semantic distance threshold.

The reranking and relevance scores are heuristic ranking signals, not calibrated confidence probabilities.

## Technology Stack

| Category | Technology |
|---|---|
| Programming language | Python |
| API framework | FastAPI |
| ASGI server | Uvicorn |
| Data validation | Pydantic |
| Relational database | SQLite |
| Vector database | ChromaDB |
| Local LLM runtime | Ollama |
| Language model | Qwen 2.5 3B |
| Embedding model | nomic-embed-text |
| Keyword retrieval | BM25 / rank-bm25 |
| Rank fusion | Reciprocal Rank Fusion |
| Reranking | Weighted heuristic scoring |
| Workflow orchestration | LangGraph |
| Workflow persistence | SQLite-backed LangGraph checkpoints |
| Testing | Pytest, HTTPX |
| Version control | Git and GitHub |

## Project Structure

    ai-incident-copilot/
    ├── src/
    │   ├── __init__.py
    │   ├── advanced_retrieval.py
    │   ├── approval_workflow.py
    │   ├── auth.py
    │   ├── database.py
    │   ├── hybrid_retrieval.py
    │   ├── ingest_knowledge.py
    │   ├── investigation.py
    │   ├── keyword_retrieval.py
    │   ├── main.py
    │   ├── models.py
    │   ├── rank_fusion.py
    │   ├── relevance_filter.py
    │   ├── reranking.py
    │   └── retrieval.py
    ├── tests/
    │   ├── test_advanced_integration.py
    │   ├── test_advanced_retrieval.py
    │   ├── test_approval_workflow.py
    │   ├── test_auth.py
    │   ├── test_evaluation_dataset.py
    │   ├── test_faithfulness.py
    │   ├── test_health.py
    │   ├── test_hybrid_retrieval.py
    │   ├── test_incident_endpoints.py
    │   ├── test_incidents.py
    │   ├── test_investigation.py
    │   ├── test_keyword_retrieval.py
    │   ├── test_logging.py
    │   ├── test_main.py
    │   ├── test_rank_fusion.py
    │   ├── test_relevance_filter.py
    │   ├── test_reranking.py
    │   └── test_retrieval.py
    ├── evaluation/
    │   ├── datasets/
    │   │   ├── incident_cases.json
    │   │   └── retrieval_holdout.json
    │   ├── results/
    │   │   └── retrieval_comparison.json
    │   ├── evaluate_retrieval.py
    │   ├── faithfulness.py
    │   ├── run_evaluation.py
    │   ├── run_faithfulness.py
    │   ├── run_golden_dataset.py
    │   ├── test_investigation_quality.py
    │   └── validate_dataset.py
    ├── docs/
    │   ├── application_incidents.md
    │   ├── authentication_incidents.md
    │   ├── database_incidents.md
    │   ├── network_incidents.md
    │   ├── resource_incidents.md
    │   └── security_incidents.md
    ├── data/
    ├── requirements.txt
    ├── .gitignore
    └── README.md

Local databases, workflow checkpoints, vector-store data, virtual environments, cache files, and secrets should remain outside version control.

## Prerequisites

- Python 3.11 or a compatible version supported by the project dependencies.
- Ollama.
- Git.

The latest development validation was performed using Python 3.13.

## Setup and Installation

### 1. Clone the repository

    git clone https://github.com/Meghana-k00/ai-incident-copilot.git
    cd ai-incident-copilot

### 2. Create a virtual environment

On macOS or Linux:

    python3 -m venv .venv
    source .venv/bin/activate

### 3. Install dependencies

    python -m pip install -r requirements.txt
    python -m pip check

### 4. Install and prepare Ollama

Install Ollama from:

https://ollama.com/

Download the required models:

    ollama pull qwen2.5:3b
    ollama pull nomic-embed-text

Ensure Ollama is running locally before performing knowledge ingestion or AI-assisted investigations.

### 5. Index the incident knowledge base

    python -m src.ingest_knowledge

This command loads the incident knowledge documents into the ChromaDB collection.

The current knowledge base contains six Markdown documents.

### 6. Start the application

    python -m uvicorn src.main:app --reload

Available interfaces:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Health endpoint: http://127.0.0.1:8000/health

The application initializes its database, retrieval resources, and approval workflow checkpointing during startup.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message and status |
| GET | `/health` | API health response |
| POST | `/incidents` | Create an incident |
| GET | `/incidents` | List incidents |
| GET | `/incidents/{incident_id}` | Retrieve an incident |
| PATCH | `/incidents/{incident_id}/status` | Update incident status |
| DELETE | `/incidents/{incident_id}` | Delete an incident |
| POST | `/incidents/{incident_id}/investigate` | Generate AI-assisted investigation findings |
| POST | `/incidents/{incident_id}/approval-request` | Create an approval request |
| GET | `/approvals/pending` | List pending approvals; authentication required |
| GET | `/approvals/{approval_id}` | Retrieve an approval; authentication required |
| POST | `/approvals/{approval_id}/decision` | Record reviewer decision and resume workflow; authentication required |

Incident-management endpoints and approval-request creation do not currently have equivalent reviewer protection.

## Example: Create an Incident

Send a POST request to `/incidents` with the following JSON body:

    {
      "title": "Database connection timeout",
      "description": "The application is unable to connect to the database. Connection attempts are timing out.",
      "severity": "high",
      "service_name": "order-service",
      "status": "open"
    }

A successful request returns HTTP 201 and the created incident record.

Accepted fields and validation rules are defined by the application's request models.

## AI-Assisted Investigation

Send a POST request to:

    /incidents/{incident_id}/investigate

The investigation workflow processes incident information, retrieves relevant knowledge through its configured retrieval path, and generates findings using the local language model.

The investigation output is designed to distinguish:

1. Evidence-supported observations.
2. Unverified root-cause hypotheses.
3. Recommended diagnostic checks.
4. Safe remediation suggestions.
5. Evidence gaps.

Expected error scenarios include:

- HTTP 404 — incident not found.
- HTTP 422 — invalid investigation input.
- HTTP 503 — investigation runtime failure, such as an unavailable Ollama service.

AI-generated recommendations require verification before operational use.

## Human Approval Workflow

### Workflow Lifecycle

1. Create an approval request for an existing incident.
2. Persist the approval request and associate it with a workflow thread.
3. Execute the LangGraph workflow until the human review step.
4. Allow an authenticated reviewer to retrieve the approval request.
5. Submit a reviewer decision.
6. Claim the decision and coordinate workflow resumption using a resume lease.
7. Resume the workflow from its saved checkpoint and record the decision.

Decision claims help coordinate repeated or conflicting decisions. Resume leases help coordinate concurrent workflow resumption attempts.

### Workflow Boundaries

- Reviewer authentication is required for approval review and decision endpoints.
- Approval-request creation does not currently require equivalent reviewer authentication.
- Automatic assignment to named team leads or agents is not implemented.
- Resume leases have a configured expiry.
- The workflow is a portfolio demonstration rather than a complete enterprise change-management platform.

## Testing and Evaluation

### Automated Testing

Run the complete automated test suite:

    python -m pytest -q

For verbose output:

    python -m pytest -v

Run the dedicated investigation-quality tests:

    python -m pytest evaluation/test_investigation_quality.py -v

### Verified Automated Test Results

**287 automated tests passed in the latest confirmed full regression run.**

| Test Category | Tests Passed |
|---|---:|
| Original regression baseline | 149 |
| BM25 keyword retrieval | 16 |
| Reciprocal Rank Fusion | 20 |
| Hybrid retrieval | 25 |
| Weighted reranking | 22 |
| Relevance filtering | 27 |
| Unified AdvancedRetriever | 22 |
| Advanced retrieval integration | 6 |
| **Total** | **287** |

The Advanced RAG upgrade introduced 138 additional automated tests.

## Comparative Retrieval Evaluation

The retrieval pipeline was evaluated against a manually authored holdout dataset containing:

- 15 evaluation queries.
- 10 relevant incident queries.
- 5 unsupported queries.
- 14 expected document matches.
- Single-domain and multi-domain incident scenarios.

Four retrieval configurations were compared using the same dataset.

| Metric | Original Semantic | Tuned Semantic | Hybrid | Advanced RAG |
|---|---:|---:|---:|---:|
| Macro Recall@3 | 50.00% | 100.00% | 100.00% | 100.00% |
| Micro Recall | 50.00% | 100.00% | 100.00% | 100.00% |
| Micro Precision | 100.00% | 51.85% | 51.85% | 77.78% |
| Micro F1 | 66.67% | 68.29% | 68.29% | 87.50% |
| Mean Reciprocal Rank | 0.70 | 1.00 | 1.00 | 0.95 |
| Unsupported Query Rejection | 100.00% | 100.00% | 100.00% | 100.00% |
| Relevant Documents Retrieved | 7/14 | 14/14 | 14/14 | 14/14 |
| Total Documents Retrieved | 7 | 27 | 27 | 18 |

### Evaluation Findings

- Increased Recall@3 from 50% to 100% compared with the original semantic baseline.
- Increased micro F1 from 66.67% to 87.50%.
- Improved micro precision from 51.85% to 77.78% compared with tuned semantic retrieval.
- Reduced unexpected document retrievals from 13 to 4 compared with tuned semantic retrieval, a reduction of 69.23%.
- Preserved all 14 expected document matches.
- Rejected all five unsupported holdout queries.

Threshold tuning accounted for the observed recall improvement. Hybrid retrieval alone did not improve aggregate metrics over tuned semantic retrieval on this dataset.

The combined reranking and relevance-filtering stages improved precision and F1 while preserving recall, with a slight reduction in MRR.

Advanced Retrieval was selected as the investigation integration candidate based on its stronger F1 score.

### Reproduce Retrieval Evaluation

Ensure Ollama is running and the knowledge base has been indexed.

    python -m evaluation.evaluate_retrieval

Dataset:

`evaluation/datasets/retrieval_holdout.json`

Evaluation report:

`evaluation/results/retrieval_comparison.json`

## Live Retrieval Validation

The default investigation retrieval node was tested using live Ollama embeddings and ChromaDB.

| Scenario | Result |
|---|---|
| Database connection failure | Passed |
| Application performance and resource exhaustion | Passed |
| Suspicious authentication activity | Passed |
| Unsupported request | Passed |

Verified results:

- Live retrieval cases passed: 4/4.
- Expected documents retrieved: 5/5.
- Unexpected documents: 0.
- Unsupported requests rejected: 1/1.

These results apply specifically to the tested scenarios.

## Golden Dataset and Faithfulness Evaluation

The incident evaluation dataset contains 10 cases, of which seven were eligible for the reported faithfulness evaluation.

The latest confirmed faithfulness evaluation following Advanced RAG integration produced:

| Metric | Result |
|---|---:|
| Dataset cases | 10 |
| Evaluated cases | 7 |
| Passed | 7 |
| Failed | 0 |
| Errors | 0 |
| Pass rate among evaluated cases | 100% |

All seven evaluated cases received a faithfulness score of 1.0 under the configured evaluator.

Run the golden dataset evaluation:

    python -m evaluation.run_golden_dataset

Run the faithfulness evaluation:

    python -m evaluation.run_faithfulness

Validate the incident dataset:

    python -m evaluation.validate_dataset

### Evaluation Limitations

- The retrieval holdout dataset contains only 15 manually authored queries and six knowledge documents.
- Four unexpected document retrievals remain in the Advanced RAG holdout results.
- Faithfulness scores are produced by the configured evaluator and are not independently verified by human experts.
- Automated tests use mocks for external dependencies where appropriate.
- Passing tests and controlled evaluations do not establish production-level accuracy or reliability.
- Retrieval latency measurements are indicative and may be affected by model warm-up and execution order.

## Security and Data Handling

- Keep environment files, credentials, tokens, and secrets outside version control.
- Exclude local SQLite databases, workflow checkpoints, and generated ChromaDB data from version control.
- Exclude Python caches and virtual environments.
- Reviewer authentication protects approval review and decision endpoints.
- Comprehensive authentication and authorization across the entire API are not implemented.
- Review security, authorization, data protection, and operational configuration before exposing the application publicly.

Ignoring a file in Git does not remove previously committed copies from repository history.

## Implementation Status

- [x] REST API and incident management.
- [x] SQLite persistence.
- [x] Local Ollama LLM integration.
- [x] ChromaDB semantic retrieval.
- [x] LangGraph investigation orchestration.
- [x] Human approval workflow.
- [x] Persistent workflow checkpoints.
- [x] Reviewer authentication.
- [x] Durable decision claims.
- [x] Resume lease coordination.
- [x] Investigation logging and error handling.
- [x] Golden incident dataset.
- [x] Faithfulness evaluation.
- [x] Expanded incident knowledge base.
- [x] BM25 keyword retrieval.
- [x] Hybrid retrieval.
- [x] Reciprocal Rank Fusion.
- [x] Weighted reranking.
- [x] Relative relevance filtering.
- [x] Unified AdvancedRetriever.
- [x] Advanced RAG investigation-node integration.
- [x] Comparative retrieval evaluation.
- [x] Live retrieval validation.
- [x] 287 passing automated tests.

## Limitations

- AI-generated findings require human verification.
- Investigation generation depends on a running Ollama service and available local models.
- Retrieval quality depends on the indexed knowledge and embedding configuration.
- The knowledge base currently contains six incident documents.
- BM25 indexes are rebuilt during retrieval, which may introduce scalability overhead for larger knowledge bases.
- Reranking uses heuristic weighted scores rather than a trained cross-encoder.
- Relevance scores are not calibrated confidence probabilities.
- The health endpoint is not a comprehensive dependency health check.
- Reviewer authentication is not applied uniformly across the entire API.
- Automatic organizational assignment, enterprise role-based permissions, and escalation policies are not implemented.
- Long-running approval workflows may require additional resume lease management.
- Production deployment, operational monitoring, and broader security validation require further work.

## Future Improvements

- Expand the knowledge base and introduce document chunking and richer metadata.
- Evaluate retrieval against larger and independently annotated incident datasets.
- Optimize BM25 index management for larger knowledge collections.
- Evaluate cross-encoder reranking and alternative retrieval strategies.
- Improve evidence attribution and citation verification.
- Introduce comprehensive API authentication and role-based authorization.
- Strengthen dependency health checks, observability, and operational monitoring.
- Improve recovery for long-running approval workflows and expired resume leases.
- Introduce deployment automation and production-oriented infrastructure.

## Disclaimer

AI Incident Copilot is intended for educational and portfolio demonstration purposes. It assists incident investigation and human-reviewed decision-making but does not independently verify root causes, guarantee remediation outcomes, or replace qualified human judgment.

The application is not presented as a production-ready incident-management or enterprise change-approval platform.