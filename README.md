# CUAD RAG — Contract Understanding Q&A

A Retrieval-Augmented Generation system that answers legal questions over real commercial contracts, built on the [CUAD (Contract Understanding Atticus Dataset)](https://huggingface.co/datasets/theatticusproject/cuad-qa). The project is less about the model and more about the system around it: a versioned data pipeline, hybrid retrieval, automated evaluation, a feedback loop, drift monitoring, and a full containerized deployment to the cloud — the complete lifecycle an ML feature needs to run in production, not just in a notebook.

**Status:** the API serves the agentic pipeline: Claude Haiku investigates the contract with retrieval tools, and a local model (v2 generation recipe) writes the grounded answer. Both were validated offline on 323 test questions before release. Retrieval, generation, evaluation, monitoring, auth and CI/CD all run end to end (see [Roadmap](#roadmap)).

![Python](https://img.shields.io/badge/python-3.11-blue)
![Docker](https://img.shields.io/badge/docker-compose-2496ED?logo=docker&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2)
![AWS](https://img.shields.io/badge/AWS-EC2%20deployed-FF9900?logo=amazonaws&logoColor=white)

---

## Overview

Given a contract and a clause category (e.g. *Governing Law*, *Termination For Convenience*, *Document Name*...), the system retrieves the relevant passages from that specific contract and generates a grounded answer with a local LLM — no answer is produced without supporting evidence from the document itself. Every answer is tied back to the clause category it belongs to, since CUAD questions are organized around 41 standardized clause types used in contract review.

Around that core Q&A loop, the project implements the surrounding machinery a real deployment needs:

- A **DVC-tracked pipeline** so every artifact (chunks, embeddings, index, eval results) is reproducible and tied to the parameters that produced it.
- **Hybrid retrieval** (dense + sparse) with a reranking step, and a retrieval depth that adapts to how hard a clause category is.
- **An agentic retrieval layer**: Claude Haiku decides what to search in the contract and when to stop; a local model writes the final answer.
- **Versioned generation recipes**: each generation setup (model, prompt, post-processing) is a named, frozen version in `params.yaml`, evaluated in its own DVC stage and MLflow run.
- **Automated evaluation**: RAGAS (Claude Haiku as the judge) for answer quality, plus deterministic checks RAGAS doesn't cover: whether the system says "not present" when a clause is genuinely absent, whether the answer cites the ground-truth clause, and whether quoted text is copied verbatim from the contract.
- A **feedback loop and drift monitoring**, scheduled to run on their own and log results to MLflow, so quality can be watched over time instead of only at training time.
- A full **Docker Compose stack** (vector DB, relational DB, experiment tracker, API, scheduler) deployed to a single AWS EC2 instance.
- **CI/CD**: every pull request runs lint and unit/integration tests; merging to `main` deploys to EC2 automatically.

## Screenshots

| Answering a question with retrieved evidence | Admin panel — feedback stats & user management |
|---|---|
| ![Q&A with retrieved passages](assets/screenshots/qa-answer.png) | ![Admin panel](assets/screenshots/admin-panel.png) |

The frontend is intentionally minimal (vanilla HTML/CSS/JS served directly by FastAPI, no frontend framework or build step) — session-cookie auth, per-user history, an autocomplete contract picker, and an admin view with feedback stats and user management (admin/user RBAC).

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline pipeline (DVC-tracked)"]
        HF["HuggingFace dataset\ntheatticusproject/cuad-qa"] --> ING[Data ingestion]
        ING --> CHK["Chunking\n(512 tokens, 50 overlap)"]
        CHK --> EMB["Embedding\ndense (bge-large) + sparse (BM25)"]
        EMB --> IDX[(Qdrant\nhybrid index)]
    end

    subgraph online["Online serving"]
        UI["Frontend\n(HTML/CSS/JS)"] --> API["FastAPI"]
        API --> AUTH[(Postgres\nauth + history + feedback)]
        API --> AGT["Agent orchestrator\nClaude Haiku tool use"]
        AGT -- search tools --> RET["Retrieval\nhybrid search + rerank"]
        RET --> IDX
        AGT -- collected passages --> GEN["Generation\nOllama (qwen3.5:4b, v2)"]
        GEN --> API
    end

    subgraph ops["Scheduled operations (Ofelia)"]
        FM["Feedback monitor\n(daily)"] --> MLF[(MLflow)]
        DM["Drift monitoring\n(weekly)"] --> MLF
        AUTH --> FM
    end

    EVAL["Evaluation\nRAGAS + LLM judge"] --> MLF
    GEN -.batch mode.-> EVAL

    style offline fill:#f5f0e8,stroke:#999
    style online fill:#eef3f8,stroke:#999
    style ops fill:#f0eef8,stroke:#999
```

Everything runs as Docker Compose services — `qdrant`, `postgres`, `mlflow`, `api` (the FastAPI app + static frontend), and `scheduler` (Ofelia, running the feedback/drift jobs inside the `api` container on a cron-like schedule). This exact stack is what's deployed as-is to a single AWS EC2 instance (see [Deployment](#deployment)).

## Key features

- **Hybrid retrieval**: dense embeddings (`BAAI/bge-large-en-v1.5`) combined with sparse BM25 (`Qdrant/bm25`) in a single Qdrant collection, followed by cross-encoder reranking (`BAAI/bge-reranker-v2-m3`).
- **Category-aware retrieval depth**: most clause categories use a standard top-k, but a set of harder "tier 3" categories (e.g. *IP Ownership Assignment*, *Non-Compete*, *Rofr/Rofo/Rofn*) retrieve and rerank a wider pool of candidates before answering.
- **Agentic retrieval**: Claude Haiku (Anthropic tool use) calls a `search_clauses` tool over the current contract, can widen the search when the first results look weak, and stops when it has enough evidence — about 2 searches and $0.011 per question. If the orchestrator fails or collects nothing, the API falls back to the plain retrieve-then-generate path.
- **Optional reasoning step**: the generation prompt can force the model to state which passage supports its answer before answering, trading latency for a (usually) better-grounded response — toggleable via config.
- **Grounded generation (v2 recipe, served)**: the model states a `Decision: PRESENT/ABSENT` before answering; an absent decision overrides any quote, and every quote is re-aligned to the exact contract text (or dropped), so no altered quote is returned (0 on the test set).
- **Evaluation beyond RAGAS**: standard RAGAS metrics (faithfulness, answer relevancy, context precision/recall, answer correctness) plus deterministic answer checks: negative cases (contracts where the clause genuinely doesn't apply, so the only correct answer is "not present"), ground-truth citation, and verbatim-quote fidelity. Changes are compared on the same questions with a paired exact McNemar test, against success criteria written down before each test-set run. Judge scores are cached by their exact inputs, so unchanged answers are never re-billed.
- **Feedback loop + drift monitoring**: user 👍/👎 feedback is persisted, and two scheduled jobs (daily feedback review, weekly drift evaluation) re-run the evaluation pipeline and log fresh metrics to MLflow — so regressions are visible over time, not just at the last training run.
- **Auth & RBAC**: cookie-session authentication, PBKDF2-hashed passwords, admin/user roles, per-user Q&A history.
- **Fully containerized, cloud-deployed**: the same `docker-compose.yml` runs locally and on a single AWS EC2 instance, started/stopped on demand to control cost.

## Tech stack

| Layer | Tools |
|---|---|
| Data & config | HuggingFace `datasets`, pandas, PyYAML, `python-box`, DVC |
| Embeddings & retrieval | `sentence-transformers`, LlamaIndex, Qdrant (hybrid dense + sparse), `fastembed` (BM25) |
| Generation | Ollama (local LLM serving): `qwen3.5:4b` (served, v2 recipe), `qwen2.5:7b` (v1 recipe) |
| Agent orchestration | Anthropic Claude Haiku 4.5 (tool use) |
| Evaluation | RAGAS, Anthropic Claude (LLM judge), `nomic-embed-text` |
| Backend | FastAPI, Uvicorn, psycopg2, `itsdangerous` (signed session cookies) |
| Frontend | Vanilla HTML / CSS / JS (no framework, no build step) |
| Experiment tracking | MLflow (Postgres backend store, filesystem artifact store) |
| Orchestration & scheduling | Docker Compose, Ofelia (cron-like job scheduler for containers) |
| Testing & quality | pytest (unit + integration), ruff, GitHub Actions (CI) |
| Infra / deployment | Docker, AWS EC2, GitHub Actions (CD over SSH) |

## Pipeline stages

The core pipeline is defined as DVC stages (`dvc.yaml`) and can also be run directly via `python main.py <stage>`:

| Stage | What it does | Why |
|---|---|---|
| `data_ingestion` | Downloads the CUAD dataset from HuggingFace, deduplicates contracts, cleans text | One canonical, versioned source of truth for all downstream stages |
| `chunking` | Splits cleaned contracts into 512-token chunks (50-token overlap), tokenized with `bge-small-en-v1.5` | Chunk boundaries aligned with the embedding model's own tokenizer |
| `embedding_indexing` | Embeds chunks with a dense model and a sparse BM25 model, indexes both into a single Qdrant collection | Hybrid search catches both semantic matches and exact-term matches (contract language is often exact-phrase-sensitive) |
| `eval_samples` | Samples positive (clause present) and negative (clause absent) question/contract pairs per category | Evaluation needs both cases — most RAG evaluation setups only check the positive case |
| `generation` | Runs retrieval + generation in batch over the sampled questions | Produces the raw answers that get scored in the next stage |
| `evaluation` | Scores answers with RAGAS, plus deterministic checks for negative cases and quote fidelity; logs everything to MLflow | Positive and negative cases need different scoring logic — RAGAS alone doesn't reliably detect "model hallucinated a clause that isn't there" |

The agentic path has its own stages in the same `dvc.yaml`, run offline for evaluation:

| Stage | What it does | Why |
|---|---|---|
| `agent_orchestration` | Claude Haiku investigates each sampled question with search tools and saves its trajectory | Paid step, run once; every generation version reuses the same trajectories |
| `agent_generation@<version>` | Generates answers from the saved trajectories with one generation recipe | Compares generators on identical evidence |
| `agent_evaluation@<arm>` | Scores one arm (`baseline`, `agent`, `agent_v2`) and logs it as its own MLflow run | Each arm is reproducible and comparable side by side |

Two more stages run **operationally** rather than as part of the DVC pipeline — scheduled inside the running container via Ofelia, not triggered by `dvc repro`:

| Stage | Schedule | What it does |
|---|---|---|
| `feedback_monitor` | Daily | Reviews recent user feedback (👍/👎) collected through the app and logs a summary to MLflow |
| `drift_monitoring_evaluation` | Weekly | Re-runs the evaluation pipeline on a fresh sample and logs it to MLflow under its own experiment, so metric trends over time are comparable run to run |

## Results

v1 baseline (the first served pipeline), RAGAS scores on the sampled positive cases (clause present); negative cases are scored separately, see below:

| Metric | Score |
|---|---|
| Faithfulness | 0.69 |
| Answer relevancy | 0.65 |
| Context precision | 0.64 |
| Context recall | 0.70 |
| Answer correctness | 0.49 |

These are first-baseline numbers, not a tuned result — retrieval parameters, prompting, and the generation model are all still being iterated on (see [Roadmap](#roadmap)). They're published here rather than hidden because tracking them honestly, version over version, is the point of having MLflow and a monitoring loop in the first place.

### Agentic retrieval and generation v2 (offline, 323 questions: 205 positive, 118 negative)

| | Baseline (v1) | Agent + v1 generator | Agent + v2 generator |
|---|---|---|---|
| Positive questions answered correctly | 104 | 110 | **128** |
| False positives (negatives) | 13 | 13 | 13 |
| Altered quotes | 16 | 20 | **0** |
| Faithfulness | 0.69 | 0.69 | **0.74** |
| Answer correctness | 0.49 | 0.51 | 0.53 |
| Answer relevancy | 0.65 | 0.65 | 0.65 |
| Context precision | 0.64 | 0.66 | 0.65 |
| Context recall | 0.70 | **0.78** | 0.78 |
| Generation latency (p50) | not measured | 16.5 s | **13.6 s** |
| Agent orchestration latency (p50) | — | 6.4 s | 6.4 s |

Each step was judged against criteria fixed before the test-set run: agent vs baseline, 6 gains / 0 losses (p = 0.031); v2 vs v1 generator, 34 gains / 16 losses (p = 0.015). Re-judging identical inputs moves RAGAS scores by about 0.01–0.02, so smaller differences are not meaningful. The API now serves the last column (agent + v2 generator). Latencies were measured offline on an Apple M1 Pro GPU, not on the CPU-only EC2 instance.

## Repository structure

```
├── main.py                    # CLI entrypoint: python main.py <stage>
├── config/config.yaml         # paths & infra config (non-tunable)
├── params.yaml                 # tunable hyperparameters (tracked by DVC)
├── dvc.yaml / dvc.lock         # pipeline definition & reproducibility lock
│
├── src/
│   ├── components/            # core logic: chunking, embedding_indexing, retrieval,
│   │                           # generation, prompts, answer_postprocessing, agent,
│   │                           # agent_prompts, evaluation, answer_metrics, feedback_monitor
│   ├── pipeline/               # thin orchestration wrappers around each component
│   ├── config/                 # ConfigurationManager (yaml -> typed config objects)
│   ├── entity/                 # dataclasses describing each stage's config
│   ├── api/                    # FastAPI app: main, auth, admin, schemas
│   └── frontend/static/        # HTML/CSS/JS served by FastAPI
│
├── docker/
│   ├── docker-compose.yml      # qdrant, postgres, mlflow, api, scheduler
│   ├── api.Dockerfile
│   └── mlflow.Dockerfile
│
├── .github/workflows/          # ci.yaml (lint + tests), cd.yaml (deploy main to EC2)
│
├── tests/
│   ├── unit/
│   └── integration/
│
└── notebook/                   # exploratory notebooks and pre-registered test-set verdicts
```

## Getting started

### Run the full stack with Docker Compose

```bash
cp .env.example .env     # fill in POSTGRES_* and ANTHROPIC_API_KEY, add SESSION_SECRET_KEY / BOOTSTRAP_ADMIN_* (see below)
docker compose --env-file .env -f docker/docker-compose.yml up -d --build   # from the repo root
```

This starts Qdrant (`:6333`), Postgres (`:5432`), MLflow (`:5001`), the API + frontend (`:8000`), and the Ofelia scheduler. Ollama itself runs on the host (not inside Compose) — install it separately and make sure the model of the served generation version is pulled: in `params.yaml`, `generation.version` names a recipe in `generation_versions`, whose `llm_model_name` is the model to pull (`ollama pull qwen3.5:4b` for the served `v2`).

Required environment variables (`.env`):

| Variable | Purpose |
|---|---|
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | Shared by the `postgres`, `mlflow`, and `api` services |
| `ANTHROPIC_API_KEY` | Claude: the agent orchestrator behind every answer, and the RAGAS judge in evaluation |
| `SESSION_SECRET_KEY` | Signs session cookies |
| `BOOTSTRAP_ADMIN_USERNAME` / `BOOTSTRAP_ADMIN_PASSWORD` | First admin account, created on API startup |

### Run a single pipeline stage

```bash
python main.py chunking                    # any stage name from main.py
dvc repro -s agent_generation@v2           # -s: run only this stage, not the stages upstream of it
```

Avoid a bare `dvc repro`: it re-runs every out-of-date upstream stage, including the paid agent orchestration.

## Deployment

![EC2 instance running the full stack](assets/screenshots/ec2-instance.png)

The same `docker-compose.yml` is deployed as-is on a single AWS EC2 instance (Ubuntu 24.04, sized to run the whole stack — vector DB, relational DB, experiment tracker, API, and the local LLM — on one box), started and stopped on demand rather than left running continuously.

Deployment is automated: a push to `main` triggers a GitHub Actions workflow that starts the instance if it is stopped, resets it to `main` over SSH, rebuilds the stack, smoke-tests the API on `:8000`, and stops the instance again if it was stopped before the run. A few deployment-specific details worth calling out:

- **Linux Docker networking**: unlike Docker Desktop, native Linux Docker doesn't resolve `host.docker.internal` automatically — it needs `extra_hosts: ["host.docker.internal:host-gateway"]` in the Compose file, and Ollama must be told to bind `0.0.0.0` instead of `127.0.0.1` (via a systemd override) to be reachable from containers.
- **Memory**: running the embedding model, reranker, Qdrant, Postgres, MLflow, and a 4B-parameter LLM on one modestly-sized instance is tight. A swap file was added as a safety net against OOM kills, and `OLLAMA_KEEP_ALIVE` is set so the model isn't repeatedly unloaded/reloaded between requests (reloading it from disk costs tens of seconds on its own).
- **No GPU**: the LLM runs on CPU only, which is the main latency bottleneck in this deployment — this is a known, accepted tradeoff for a free/low-budget learning deployment, not a target end state.
- **Cost control**: no Elastic IP is reserved, so the instance's public IP changes on every stop/start — intentional, since the instance is only started for active use and stopped otherwise to minimize cost.

## Testing & code quality

```bash
pytest           # unit + integration tests
ruff check .     # linting
```

Integration tests run against a real Postgres instance rather than mocks, to catch schema/query issues mocks would hide. CI runs the same lint and test suite on every pull request to `dev` and `main`, with Postgres and Qdrant as service containers.

## Roadmap

The API serves the agentic pipeline with the v2 generator. Planned next:

- Track per-request agent cost and latency in production (today they are only logged).
- Extend drift monitoring to the agentic pipeline (it still evaluates the plain retrieve-then-generate path).
- Cross-clause checks (questions that need several clauses at once), which CUAD does not test natively.
