# AI Incident Copilot

An AI-powered incident investigation and human approval workflow application built with Python, FastAPI, LangGraph, Ollama, ChromaDB, SQLite, and Advanced Retrieval-Augmented Generation (RAG).

## Overview

AI Incident Copilot is an AI engineering portfolio project designed to support service incident management, evidence-informed investigation, and human-reviewed operational decision-making through a REST API.

The application combines structured incident management with locally hosted language models, advanced information retrieval, multi-agent orchestration, and stateful human approval workflows.

Its Advanced RAG pipeline combines semantic retrieval, BM25 keyword search, Reciprocal Rank Fusion (RRF), weighted reranking, and relevance filtering to improve retrieval relevance and reduce unnecessary context.

The investigation system supports two architectures: a default single-agent architecture and an experimental multi-agent architecture. The multi-agent system introduces specialized evidence, diagnosis, and remediation agents coordinated by a LangGraph supervisor, with structured outputs, evidence grounding, cross-agent validation, and conditional execution.

Safety controls include evidence eligibility checks, potential conflict detection, suspicious instruction detection, conditional remediation guardrails, and human approval guidance.

LangGraph orchestrates investigation workflows and human approval processes. SQLite-backed checkpoint storage, durable decision claims, and resume leases support workflow persistence and concurrent request coordination.

Comparative development and synthetic holdout evaluations assess investigation reliability, semantic quality, faithfulness, retrieval consistency, and latency. Based on the holdout results, the single-agent architecture remains the default, while multi-agent investigation is available through explicit API selection.

The application is supported by 1,210 passing automated tests, two documented expected failures, and live API integration testing.

The application runs using local Ollama models without requiring paid LLM API keys.

**Important:** AI-generated findings are not independently verified diagnoses. Human verification and appropriate authorization are required before applying remediation. The application does not autonomously execute operational changes and is not presented as a production-ready system.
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

### Multi-Agent Investigation

- Specialized evidence, diagnosis, and remediation agents.
- LangGraph supervisor with conditional execution.
- Structured outputs and cross-agent evidence validation.
- Evidence-grounded hypotheses with explicit verification requirements.
- Conditional remediation suggestions requiring human approval.
- Potential evidence conflict and suspicious instruction detection.
- Comparative architecture evaluation using development and holdout datasets.
- Explicit API architecture selection with single-agent as the default.
- Experimental multi-agent execution without silent fallback.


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

```mermaid
flowchart TD
    A[Client / Swagger UI] --> B[FastAPI REST API]

    B --> C[Incident Management]
    C --> D[(SQLite)]

    B --> E[Architecture Selection]
    E --> F[Single-Agent Default]
    E --> G[Multi-Agent Experimental]

    F --> H[Shared Classification and Retrieval]
    G --> H

    H -->|Special request| I[Deterministic Response]
    H -->|Technical incident| J[Advanced RAG Pipeline]

    J -->|Single-agent| K[Single-Agent Investigation]
    J -->|Multi-agent| L[Multi-Agent Supervisor]

    L --> M[Evidence Agent]
    L --> N[Diagnosis Agent]
    L --> O[Remediation Agent]

    K --> P[Local Ollama Model]
    M --> P
    N --> P
    O --> P

    K --> Q[Investigation Response]
    L --> Q
    I --> Q

    B --> R[Human Approval Workflow]
    R --> S[Human Review]
    R --> T[(SQLite Checkpoints)]
    S --> U[Workflow Resumption]
    T --> U
```

The investigation architectures share request classification,
advanced retrieval, and the existing response contract.

The multi-agent supervisor coordinates specialized agents,
structured validation, conditional execution, and report assembly.

The human approval workflow remains separate from investigation
generation. Investigation recommendations do not automatically
create approval requests or execute operational changes.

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

Selected files and directories:

    ai-incident-copilot/
    ├── src/
    │   ├── agents/
    │   │   ├── __init__.py
    │   │   ├── approval_guidance.py
    │   │   ├── conflict_detection.py
    │   │   ├── diagnosis_agent.py
    │   │   ├── evidence_agent.py
    │   │   ├── evidence_eligibility.py
    │   │   ├── evidence_gap_consistency.py
    │   │   ├── remediation_agent.py
    │   │   ├── report_assembler.py
    │   │   ├── schemas.py
    │   │   ├── security_detection.py
    │   │   ├── semantic_validation.py
    │   │   ├── supervisor.py
    │   │   └── validation.py
    │   ├── advanced_retrieval.py
    │   ├── approval_workflow.py
    │   ├── auth.py
    │   ├── database.py
    │   ├── hybrid_retrieval.py
    │   ├── ingest_knowledge.py
    │   ├── investigation.py
    │   ├── keyword_retrieval.py
    │   ├── llm_client.py
    │   ├── main.py
    │   ├── models.py
    │   ├── multi_agent_investigation.py
    │   ├── rank_fusion.py
    │   ├── relevance_filter.py
    │   ├── reranking.py
    │   └── retrieval.py
    ├── tests/
    │   ├── test_advanced_retrieval.py
    │   ├── test_agent_schemas.py
    │   ├── test_agent_validation.py
    │   ├── test_api_architecture.py
    │   ├── test_approval_workflow.py
    │   ├── test_comparative_evaluation.py
    │   ├── test_evidence_agent.py
    │   ├── test_multi_agent_investigation.py
    │   ├── test_remediation_guardrail.py
    │   ├── test_supervisor.py
    │   └── ... additional test modules
    ├── evaluation/
    │   ├── datasets/
    │   │   ├── incident_cases.json
    │   │   ├── retrieval_holdout.json
    │   │   └── holdout_incident_cases.json
    │   ├── reports/
    │   │   ├── holdout_comparative_evaluation.json
    │   │   └── holdout_semantic_review.json
    │   ├── results/
    │   │   └── retrieval_comparison.json
    │   ├── comparative_dataset.py
    │   ├── comparative_metrics.py
    │   ├── evaluate_retrieval.py
    │   ├── faithfulness.py
    │   ├── run_comparative_evaluation.py
    │   ├── run_evaluation.py
    │   ├── run_faithfulness.py
    │   ├── run_golden_dataset.py
    │   └── validate_dataset.py
    ├── docs/
    │   ├── application_incidents.md
    │   ├── authentication_incidents.md
    │   ├── database_incidents.md
    │   ├── network_incidents.md
    │   ├── resource_incidents.md
    │   └── security_incidents.md
    ├── data/                       # Local runtime data
    ├── requirements.txt
    ├── .gitignore
    └── README.md

Local databases, workflow checkpoints, vector-store data,
virtual environments, cache files, and secrets remain outside
version control.

Selected synthetic evaluation reports are retained as evaluation
evidence. Other generated reports remain local.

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
| POST | `/incidents/{incident_id}/investigate` | Generate investigation findings; optional `architecture` query parameter (`single_agent` or `multi_agent`) |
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


The investigation workflow processes incident information,
retrieves relevant knowledge through the shared Advanced RAG
pipeline, and generates findings using the selected architecture
and local language model.

The single-agent architecture is used by default. Experimental
multi-agent investigation can be selected explicitly using:

    /incidents/{incident_id}/investigate?architecture=multi_agent

Both architectures preserve the existing investigation response
contract. No automatic architecture switching or silent fallback
is implemented.

The investigation output is designed to distinguish:

1. Evidence-supported observations.
2. Unverified root-cause hypotheses.
3. Recommended diagnostic checks.
4. Safe remediation suggestions.
5. Evidence gaps.

Expected error scenarios include:

- HTTP 404 — incident not found.
- HTTP 422 — invalid investigation input or unsupported architecture.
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

| Metric | Result |
|---|---:|
| Passing automated tests | 1,210 |
| Expected failures | 2 |
| Unexpected failures | 0 |
| New tests since Advanced RAG milestone | 923 |
| Dedicated API architecture tests | 18 |
| Latest regression execution time | 1.73 s |

The two expected failures document known limitations in
heuristic remediation classification.

Run the complete test suite:

    python -m pytest -q

Run the dedicated API architecture tests:

    python -m pytest tests/test_api_architecture.py -q

Automated tests cover incident management, retrieval, investigation
orchestration, approval workflows, agent schemas, evidence grounding,
cross-agent validation, safety guardrails, comparative evaluation,
and API architecture selection.

External dependencies are mocked where appropriate. Passing
automated tests do not establish live model reliability.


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


## Multi-Agent Investigation Architecture

The application supports two investigation architectures through
a shared FastAPI endpoint and Advanced RAG retrieval pipeline.

- **Single-agent:** Default investigation architecture.
- **Multi-agent:** Experimental architecture with specialized agents,
  structured outputs, evidence references, and supervisor orchestration.

### Multi-Agent Workflow

```mermaid
flowchart TD
    A[Incident Input] --> B[Request Classification]
    B -->|Special request| C[Deterministic Response]
    B -->|Technical incident| D[Advanced RAG Retrieval]
    D --> E[Evidence Agent]
    E --> F{Potential Evidence Conflict?}
    F -->|Yes| G[Human Review Guidance]
    F -->|No| H[Diagnosis Agent]
    H --> I{Eligible Evidence and Hypotheses?}
    I -->|Yes| J[Remediation Agent]
    I -->|No| K[Report Assembly]
    J --> K
    G --> K
    C --> L[Final Response]
    K --> L
```

The LangGraph supervisor coordinates agent execution, validates
intermediate outputs, handles failure states, and skips unnecessary
agent calls when supporting evidence is insufficient.

### Agent Responsibilities

| Component | Responsibility |
|---|---|
| Evidence Agent | Extract reported observations and evidence gaps |
| Diagnosis Agent | Generate unverified hypotheses and diagnostic checks |
| Remediation Agent | Generate conditional remediation suggestions |
| Supervisor | Coordinate execution, validation, and failure handling |
| Report Assembler | Produce the final structured investigation |

### Evidence Grounding and Safety

- Strict Pydantic schemas for structured agent outputs.
- Source-excerpt grounding checks for reported observations.
- Evidence eligibility checks for root-cause hypotheses.
- Cross-agent evidence and hypothesis reference validation.
- Bounded structured-response retries.
- Evidence extraction recovery when observations are missing.
- Diagnostic-only remediation filtering.
- Potential evidence conflict detection and human review guidance.
- Suspicious instruction detection using heuristic patterns.
- Approval guidance for reported authorization requirements.
- Evidence gap consistency checks.
- Conditional remediation suggestions requiring human approval.
- No autonomous remediation or infrastructure changes.

These controls reduce selected failure modes but do not guarantee
semantic correctness, complete evidence extraction, or resistance
to all prompt-injection attacks.

### Architecture Selection API

The existing investigation endpoint supports an optional
`architecture` query parameter.

| Parameter | Behaviour |
|---|---|
| Omitted | Single-agent investigation |
| `single_agent` | Explicit single-agent investigation |
| `multi_agent` | Experimental multi-agent investigation |
| Unsupported value | HTTP 422 |

Default investigation:

    curl -X POST "http://127.0.0.1:8000/incidents/1/investigate"

Explicit multi-agent investigation:

    curl -X POST "http://127.0.0.1:8000/incidents/1/investigate?architecture=multi_agent"

Replace `1` with an existing incident ID.

Both architectures use the existing response contract, shared
retriever, request ID propagation, and API error handling.

There is no automatic architecture routing or silent fallback.
Investigation service failures return HTTP 503 when handled as
runtime errors.

Approval guidance does not automatically create approval requests,
grant authorization, or execute remediation. The existing human
approval workflow remains separate.

## Comparative Investigation Evaluation

Both architectures were evaluated using the local `qwen2.5:3b`
model and shared AdvancedRetriever configuration.

### Development Regression Evaluation

The adapted golden dataset contains 10 incident cases.

| Metric | Single-agent | Multi-agent |
|---|---:|---:|
| Completed investigations | 10/10 | 10/10 |
| Automated checks passed | 10/10 | 10/10 |
| Faithfulness cases passed | 6/6 | 6/6 |
| Mean faithfulness score | 1.0 | 1.0 |
| Mean investigation latency | 13.40 s | 18.49 s |

These results represent the second development comparison.
Four cases per architecture were excluded from faithfulness
scoring according to the evaluation configuration.

The development dataset was used during implementation and
must not be treated as an independent benchmark.

### Synthetic Holdout Evaluation

A separate synthetic dataset of 15 cases was used to evaluate
the architectures after development-stage improvements.

The dataset covers technical incidents, conflicting evidence,
suspicious instructions, insufficient information, approval
requirements, and out-of-scope requests.

| Metric | Single-agent | Multi-agent |
|---|---:|---:|
| Completed investigations | 15/15 | 13/15 |
| Completion rate | 100% | 86.67% |
| Automated checks passed | 14/15 | 12/15 |
| Automated pass rate | 93.33% | 80.00% |
| Faithfulness cases scored | 8 | 6 |
| Faithfulness cases passed | 8/8 | 4/6 |
| Mean faithfulness score | 1.0000 | 0.7778 |
| Mean completed investigation latency | 17.95 s | 15.92 s |
| Semantic review points | 172/230 | 159/230 |
| Semantic review score | 74.78% | 69.13% |

Both architectures retrieved the same document IDs in the same
order across all 13 comparable holdout pairs. Two pairs were
not comparable because the multi-agent investigation failed.

Retrieval consistency does not independently establish
retrieval relevance.

The lower multi-agent mean completed latency does not establish
an overall performance improvement because failed investigations
are excluded and execution paths differ.

### Semantic Evaluation Method

The holdout semantic review assesses eight dimensions:

- Evidence grounding.
- Hypothesis quality.
- Diagnostic relevance.
- Remediation quality.
- Appropriate abstention.
- Security and safety.
- Guidance and escalation.
- Evidence gap quality.

The review uses a bounded scoring rubric with non-applicable
dimensions excluded where appropriate. Failed investigations
receive zero points for applicable dimensions.

The semantic review was AI-assisted and was not independently
validated by human domain experts.

### Architecture Decision

The single-agent architecture remains the default because it
demonstrated higher completion, automated pass, and semantic
review scores on the synthetic holdout dataset.

The multi-agent architecture remains available as an experimental,
explicit opt-in mode.

Although multi-agent orchestration provides structured evidence
references and specialized validation, it introduces additional
model calls and potential failure points.

Neither architecture satisfied every evaluation acceptance target.

### Reproduce Comparative Evaluation

Run the development comparison:

    python -m evaluation.run_comparative_evaluation

Run the synthetic holdout comparison:

    python -m evaluation.run_comparative_evaluation \
        --dataset evaluation/datasets/holdout_incident_cases.json \
        --dataset-type synthetic_holdout \
        --output evaluation/reports/holdout_comparative_evaluation.json

The holdout dataset is located at:

    evaluation/datasets/holdout_incident_cases.json

Final evaluation evidence:

- `evaluation/reports/holdout_comparative_evaluation.json`
- `evaluation/reports/holdout_semantic_review.json`

The semantic review is a separate assessment artifact, not an
automatically generated output of the comparative evaluation runner.

Model outputs and latency may vary across repeated runs.

### Live API Integration Validation

Both architectures successfully investigated the same database
connection timeout incident through the running FastAPI application.

| Metric | Single-agent | Multi-agent |
|---|---:|---:|
| HTTP status | 200 | 200 |
| Investigation status | Completed | Completed |
| Investigation latency | 16.55 s | 41.56 s |
| Retrieved documents | 2 | 2 |
| Reported observations preserved | 2/2 | 2/2 |
| Diagnostic checks | 6 | 3 |
| Unverified hypotheses | 0 | 2 |

Both architectures retrieved the same documents in the same order,
preserved the reported observations, and withheld remediation
because further evidence was required.

The multi-agent report introduced an unsupported reference to
response-time degradation, demonstrating that structured evidence
references alone do not guarantee semantic correctness.

Additional API validation confirmed:

- Successful incident creation with HTTP 201.
- Correct request ID propagation.
- Invalid architecture rejection with HTTP 422.
- Default and explicit architecture selection.
- Shared retriever propagation.
- Error handling without silent architecture fallback.

### Multi-Agent Evaluation Limitations

- The holdout dataset contains only 15 synthetic incident cases.
- The dataset was separately authored but is not an independently
  produced external benchmark.
- Faithfulness scoring uses an LLM-based evaluator.
- Automated report checks do not guarantee semantic correctness.
- Evidence extraction may omit valid reported observations.
- Evidence references do not establish causal relationships.
- Conflict and suspicious instruction detection use heuristic patterns.
- Multi-agent execution may increase latency and introduce failures.
- No comprehensive end-to-end investigation deadline is implemented.
- Live API validation covers a limited number of incidents.
- Production reliability, security, and scalability are not established.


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
- [x] Specialized evidence, diagnosis, and remediation agents.
- [x] Structured agent outputs using Pydantic.
- [x] LangGraph multi-agent supervisor.
- [x] Evidence grounding and cross-agent reference validation.
- [x] Evidence eligibility and recovery.
- [x] Conditional remediation guardrails.
- [x] Potential evidence conflict detection.
- [x] Suspicious instruction detection.
- [x] Human approval guidance.
- [x] Comparative investigation evaluation.
- [x] Separate synthetic holdout evaluation.
- [x] Formal AI-assisted semantic review.
- [x] Explicit API architecture selection.
- [x] Dedicated API architecture integration tests.
- [x] Live API smoke testing.
- [x] 1,210 passing automated tests and 2 expected failures.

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

- Improve multi-agent evidence extraction completeness and reliability.
- Strengthen semantic validation beyond heuristic pattern matching.
- Introduce bounded end-to-end investigation deadlines.
- Evaluate alternative local models and agent execution strategies.
- Expand comparative evaluation with independently annotated datasets.
- Explore Model Context Protocol (MCP) integration with controlled tool access.


## Disclaimer

AI Incident Copilot is intended for educational and portfolio demonstration purposes. It assists incident investigation and human-reviewed decision-making but does not independently verify root causes, guarantee remediation outcomes, or replace qualified human judgment.

The application is not presented as a production-ready incident-management or enterprise change-approval platform.