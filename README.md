# Enterprise AI Knowledge & Operations Assistant

[![Python checks](https://github.com/DakshMishra1/enterprise-ai-assistant/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/DakshMishra1/enterprise-ai-assistant/actions/workflows/ci.yml)

Search enterprise policies, ask questions with verifiable source quotations, and run read-only operations reports from one local Streamlit app. The demo runs on synthetic documents and a fictional operations database.

**Demo Link** - "https://youtu.be/WqmvwJuorQo"

## At a glance

- **Answers with sources.** A local Qwen model selects quotations. The API verifies the text and citation, and supports abstention when evidence is insufficient.
- **Two retrieval methods over one corpus.** Compare BM25 with CPU MiniLM embeddings. SQLite stores the passages, and Chroma maintains a rebuildable vector index.
- **Policy and operations in one answer.** A bounded LangGraph workflow combines document evidence with one of six predefined SQL reports. Live regression tests verified a combined answer and persistence after an API restart.

| Verified result | Scope |
| --- | --- |
| **100% Recall@3** with dense retrieval | Original policy-conflict challenge, 30 answerable held-out questions across 25 documents |
| **75.0% original** and **92.5% follow-up** reference-match proxy | Dense retrieval plus Qwen on 40 questions. The follow-up reused the observed split as a regression check |
| **76 default tests passed per OS**, plus **2 real embedding tests** | Hosted Windows and Ubuntu CI. The real embedding job ran on Ubuntu |

## Contents

[Demonstration](#demonstration) · [Features and architecture](#features-and-architecture) · [Repository map](#repository-map) · [Install and run](#install-and-run) · [Benchmarks](#benchmarks) · [Security and operational limits](#security-storage-and-operational-limits) · [Verification and packaging](#verification-and-packaging) · [Dependency advisory review](#dependency-advisory-review)

## Demonstration

In **Operations** mode with **BM25** retrieval, ask:

> Which stock items are below the reorder level, and what is the laptop reorder policy?

The demo returns the below-threshold rows for `DOCK-USBC` and `LAP-STD` and quotes the procurement policy’s 12-unit laptop threshold. The citation opens the source passage, and **Structured data provenance** shows the SQL and returned rows. [Run the demo locally](#install-and-run) · [Recorded verification](evaluation/results/application-verification.json)

![Live Streamlit demo showing a quoted laptop reorder policy, two matching SQL rows, and a procurement policy citation](docs/images/operations-demo.png)

## Features and architecture

- Upload, list and delete documents from Streamlit or FastAPI. Keep page or Markdown section provenance, detect duplicate content, and reconcile missing or stale vectors.
- Search with BM25 or CPU MiniLM embeddings. Inspect raw passages and retrieval scores independently of generation.
- Ask document questions. A compatible LLM selects quotations or abstains. FastAPI validates citations and displays canonical provenance alongside each quotation.
- Ask operations questions. A deterministic LangGraph workflow can run one of six read-only reports, retrieve policy evidence, or do both. Combined responses can return a report with an explicit warning when the policy question remains unanswered.

```mermaid
flowchart LR
    UI[Streamlit] -->|HTTP JSON or multipart| API[FastAPI]
    API --> Ingest[Validate, extract, and chunk]
    Ingest --> Canonical[(Canonical document SQLite)]
    Canonical --> Index[Reconcile with CPU MiniLM]
    Index --> Chroma[(Persistent Chroma)]
    API --> Retrieve[BM25 or dense retrieval]
    Retrieve --> Chroma
    Retrieve -->|Hydrate canonical passages| Canonical
    API --> Graph[LangGraph route, tools, synthesize]
    Graph --> Retrieve
    Graph --> SQL[Catalog and read-only SQL tool]
    SQL --> Ops[(Synthetic operations SQLite)]
    Retrieve --> RAG[Budgeted evidence and quotation validation]
    Graph --> RAG
    RAG <-->|OpenAI-compatible HTTP| LLM[Local llama.cpp / Qwen]
```

1. Ingestion sanitizes filenames as display basenames, validates bytes and type, and extracts page or section text. It normalizes whitespace and builds 150-word windows with 25-word overlap within each page or section. SHA-256 identifies the original content and deterministically identifies each chunk. SQLite commits the document and its chunks in one transaction.
2. SQLite is authoritative. Chroma stores normalized vectors in a collection keyed by model and revision. Reconciliation compares IDs, removes stale vectors, and batches missing embeddings. Index status is advisory. Dense retrieval resolves IDs through canonical SQLite so orphaned vectors cannot surface deleted text. BM25 builds a lexical index over canonical chunks using positive Robertson IDF, `k1=1.5` and `b=0.75`. Dense scores are `1 - cosine_distance`. Scores rank passages within a method and are uncalibrated.
3. RAG serializes the question and untrusted evidence separately, filters overt override commands in passage text, and fits passages into the message budget. The LLM emits structured abstention or quotations linked to request-local aliases such as `E1`. The backend checks each alias and whitespace-normalized quote against the same selected passage and returns canonical IDs, sources, page or section, and quotations. Any validation failure causes abstention.
4. The operations graph routes deterministically, executes up to two tools, and synthesizes by joining validated quotations and exact SQL rows. The LLM selects document quotations. SQL comes from the fixed report catalog. Streamlit calls the HTTP API and renders evidence, provenance and local session history.

| Layer | Stack |
| --- | --- |
| Runtime and packaging | Python 3.12, uv, Hatchling, frozen `uv.lock` |
| API and UI | FastAPI, Uvicorn, Pydantic Settings, HTTPX, Streamlit |
| Ingestion and storage | PyMuPDF, SQLite WAL and foreign keys, Chroma |
| Retrieval and generation | rank-bm25, Sentence Transformers, CPU PyTorch, pinned MiniLM, OpenAI-compatible chat, llama.cpp Vulkan and quantized Qwen |
| Operations and verification | LangGraph, SQLGlot, SQLite authorizer, pytest, Ruff, GitHub Actions and Docker Compose |

## Repository map

| Path | Responsibility |
| --- | --- |
| `src/enterprise_ai/api.py`, `cli.py`, `config.py`, `models.py` | HTTP endpoints, server and maintenance commands, environment settings, request and response schemas |
| `src/enterprise_ai/ingestion.py`, `storage.py`, `retrieval.py` | Extraction and identity, canonical transactions, lexical/dense search and index repair |
| `src/enterprise_ai/rag.py`, `agent.py`, `sql_tool.py` | Bounded generation protocol and evidence checks, deterministic workflow, approved read-only reports |
| `frontend/app.py`, `.streamlit/config.toml` | HTTP client and UI, local host and upload settings |
| `data/` | Six fictional Northstar Works policy documents, operations seed and licensing provenance |
| `evaluation/` | Baseline and routing datasets, 25-document challenge corpus, benchmark runners and preserved JSON results |
| `scripts/local_runtime.py`, `tests/` | Pinned Windows LLM download and launcher, automated regressions and opt-in integration suites |
| `.github/workflows/ci.yml`, `Dockerfile`, `compose.yaml` | Windows/Ubuntu CI configuration, image and two-service local container configuration |
| `pyproject.toml`, `uv.lock`, `.python-version`, `.env.example` | Dependency metadata, exact resolution, Python series, public configuration template |

## Install and run

Install uv (verified with **0.10.6**) and run from the repository root. The local app was verified on Windows x64 with CPython **3.12.12**. Hosted Ubuntu verification covers the default and real embedding tests. The lock also includes CPU PyTorch wheels for Apple Silicon macOS 14+, which was reviewed statically. The pinned LLM helper is Windows x64/Vulkan specific. Initial setup requires network access and disk space for dependencies and model caches. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```powershell
uv python install 3.12.12
uv sync --frozen --python 3.12.12
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv run --frozen enterprise-ai demo
```

On Bash, use `[ -f .env ] || cp .env.example .env` in place of the PowerShell copy command. The demo idempotently seeds six documents and four operations tables, and builds the index. Use `uv run --frozen enterprise-ai demo --no-index` for BM25 and SQL without downloading MiniLM. Dense search becomes available after index reconciliation downloads the pinned embedding snapshot.

### Windows local LLM

In terminal 1, download once and start the checked runtime. Use an ignored directory with at least 3 GB of free space or set `$runtimeDir` to an existing verified runtime directory.

```powershell
$runtimeDir = Join-Path $PWD '.cache/llama'
uv run --frozen python scripts/local_runtime.py download --directory $runtimeDir
uv run --frozen python scripts/local_runtime.py serve --directory $runtimeDir
```

The helper verifies the official llama.cpp **b12816 Windows x64 Vulkan** archive and **Qwen2.5-3B-Instruct Q4_K_M** model against pinned SHA-256 hashes before extraction or installation. The model revision is `7dabda4d13d513e3e842b20f0d435c732f172cbe`. The download writes `runtime.json` for benchmark provenance. The launch profile uses `--host 127.0.0.1 --port 11434 --cors-origins localhost --alias qwen2.5:3b --ctx-size 4096 --n-gpu-layers 99 --parallel 1 --threads 8 --jinja`. The verified machine used an RTX 3050 with 6 GB VRAM and CPU embeddings. Check startup with `Invoke-RestMethod http://127.0.0.1:11434/v1/models`. [Pinned llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/b12816/tools/server) · [Pinned Qwen model](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe)

Set these values in `.env` for this local profile. Generation defaults to disabled. Keep it disabled to run retrieval and reports independently.

```dotenv
EA_LLM_ENABLED=true
EA_LLM_BASE_URL=http://127.0.0.1:11434/v1
EA_LLM_MODEL=qwen2.5:3b
EA_LLM_API_KEY=
EA_LLM_JSON_SCHEMA=true
EA_LLM_TIMEOUT_SECONDS=120
EA_LLM_RETRIES=1
EA_CONTEXT_TOKENS=3000
EA_OUTPUT_TOKENS=700
```

Set a matching `LLAMA_API_KEY` in the launcher environment and `EA_LLM_API_KEY` in the API environment or private `.env` to authenticate to a keyed local runtime. Provider alternatives require a compatible `/chat/completions` endpoint, `max_tokens` and JSON-object or configured JSON-Schema response support. Non-local providers require HTTPS and a key. Compatibility, cost and permitted handling of source evidence depend on the selected provider. Request prompts include the question and selected evidence.

### API and frontend

Start each in its own terminal from the repository root.

```powershell
# Terminal 2
uv run --frozen enterprise-ai serve

# Terminal 3
uv run --frozen streamlit run frontend/app.py
```

Open [Streamlit](http://127.0.0.1:8501) and [FastAPI OpenAPI docs](http://127.0.0.1:8000/docs). Both bind to loopback with these commands. Upload documents and click **Reconcile search index** to enable dense search for new passages. Use **Inspect retrieval** to examine scores and **Ask with citations** in Documents or Operations mode. Stop services with Ctrl+C.

| Endpoint | Request and result |
| --- | --- |
| `GET /health` and `GET /generation/status` | Canonical DB liveness and generation configuration, then separate local model-list readiness without inference |
| `GET /documents`, `POST /documents`, `DELETE /documents/{id}` | List canonical documents, upload multipart field `file`, delete document and clean up vectors |
| `POST /retrieve` and `POST /ask` | JSON with `question`, `method` (`dense` or `bm25`) and `top_k` (1–20). `/ask` also accepts `mode` (`documents` or `operations`) |
| `GET /index/status`, `POST /index/reconcile` | Inspect canonical/index counts, reconcile missing and stale IDs, or use `?rebuild=true` to re-embed |

Other CLI commands are `enterprise-ai ingest <paths>`, `enterprise-ai status`, `enterprise-ai index [--rebuild]` and `enterprise-ai search "<question>" --method bm25`. Use `uv run --frozen` before each. Set `EA_DATA_DIR` for the SQLite and Chroma directory, `EA_MODEL_CACHE_DIR` for embeddings, and `EA_API_URL` for the frontend. The default MiniLM snapshot is `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. See `.env.example` for defaults. Stop the backend before running CLI writes against the same data directory. Back up the runtime directory while services are stopped.

Keep private source documents outside the repository or in the ignored `private/` directory.

| Mode | Example | Expected behavior on the demo |
| --- | --- | --- |
| Documents | How many paid vacation days does a full-time employee receive? | Cite the people policy's 24 paid annual leave days |
| Documents | How long are production database snapshots retained? | Cite the platform guide's 35-day retention |
| Documents | Which cloud region hosts the order service? | Abstain on the missing fact. The policy gives recovery objectives |
| Operations | How many open tickets by department? | SQL result with six open tickets across departments and query provenance |
| Operations with BM25 | Which stock items are below the reorder level, and what is the laptop reorder policy? | SQL rows for `DOCK-USBC` and `LAP-STD` plus the below-12-unit policy quotation when supported, or a partial-response warning |

The other catalog reports cover ticket priority, average first response time, inventory balances, and incident details and durations. Reports describe the entire synthetic snapshot. Arbitrary filters and general text-to-SQL are outside the catalog.

## Benchmarks

The baseline has eight development questions (six answerable) and 40 held-out questions (30 answerable). The policy-conflict challenge has 25 documents and 52 questions, split into 12 development (eight answerable) and 40 held-out (30 answerable). The challenge tests scope, versions, distractors, multi-passage evidence and an adversarial attachment. Gold matches use source, section and quotation. Immutable result files record configurations, dataset/corpus hashes, cases, timing and errors.

### Six-document baseline

| Held-out method | Recall@1 / @3 / @5 | MRR | Retrieval median / p95 |
| --- | --- | ---: | ---: |
| BM25 | .967 / 1.000 / 1.000 | .983 | 3.71 / 5.57 ms |
| Dense | .967 / 1.000 / 1.000 | .983 | 16.18 / 18.61 ms |

On development, BM25 scored 1.000 at all cutoffs and MRR, and dense scored .833 / 1.000 / 1.000 with .917 MRR. Both methods recorded zero retrieval failures. This run measured retrieval only. [Development JSON](evaluation/results/retrieval-dev.json) · [Held-out JSON](evaluation/results/retrieval-heldout.json)

### Policy-conflict challenge with real Qwen

The original held-out run followed development-only changes and used zero retries. Dense answered the unsupported parental-leave question `challenge-held-36` using a valid vacation quote. The existing follow-up reused the same questions with a revised scope prompt and one configured retry. It is a regression measurement on an already observed split. Its improvement cannot be attributed to a single change. The follow-up prompt hash matches the audited source. Dense still failed validation on `challenge-held-15`.

| Metric | Original BM25 | Original dense | Follow-up BM25 | Follow-up dense |
| --- | ---: | ---: | ---: | ---: |
| Recall@1 / @3 / @5 | .633 / .867 / .933 | .767 / 1.000 / 1.000 | .633 / .867 / .933 | .767 / 1.000 / 1.000 |
| MRR | .759 | .883 | .759 | .883 |
| Overall answer/abstention reference-match proxy | .700 | .750 | .850 | .925 |
| Answerable cases matching every required fact | 18/30 | 21/30 | 24/30 | 27/30 |
| Emitted citation ID validity | 1.000 | 1.000 | 1.000 | 1.000 |
| Emitted quotation fidelity | 1.000 | 1.000 | 1.000 | 1.000 |
| Citation support proxy | .857 | .870 | .923 | .964 |
| Abstention on successful runs | .500 | .436 | .350 | .282 |
| Abstention on successful unanswerable cases | 10/10 | 9/10 | 10/10 | 10/10 |
| Over-abstention on successful answerable cases | .321 | .276 | .133 | .034 |
| Generation/validation failures | 2/40 | 1/40 | 0/40 | 1/40 |
| Retrieval median / p95 (ms) | 18.26 / 29.44 | 72.84 / 152.72 | 8.28 / 14.30 | 27.89 / 45.88 |
| RAG stage median / p95 (ms) | 774.88 / 1491.33 | 776.05 / 1150.84 | 843.85 / 1198.16 | 784.45 / 1105.99 |

Both challenge runs recorded zero retrieval failures. Development Recall@1 was .625 BM25 and .875 dense, with 1.000 Recall@3 for both. The follow-up development reference-match proxy was 11/12 for each method. The saved development routing comparison scored 6/8 for deterministic routing, 3/8 for the generation candidate in JSON-object mode and 1/8 for its constrained-schema variant. The application uses deterministic routing. [Original held-out JSON](evaluation/results/challenge-heldout.json) · [Follow-up JSON](evaluation/results/challenge-heldout-vacation-fix.json) · [Follow-up development JSON](evaluation/results/challenge-rag-dev-vacation-fix.json) · [Routing JSON](evaluation/results/routing-dev.json) · [Schema routing JSON](evaluation/results/routing-dev-schema.json)

**Metric definitions.** Recall@k averages the fraction of gold references retrieved within the first k hits across answerable cases. MRR averages the reciprocal rank of the first gold hit, with zero for a miss. Retrieval failures contribute zero to both. The reference-match proxy counts a valid abstention on an unanswerable case or every required reference substring in a non-abstained answer. Generation failures count as incorrect. Citation validity checks that an emitted ID resolves in retrieved evidence. Fidelity checks the whitespace-normalized quote in that passage. Citation support requires a faithful quotation, a reference fact substring and a gold evidence match. Citation metrics use emitted citations; abstention and over-abstention use successful generations for the applicable subset. Median and nearest-rank p95 are local client wall time after warmup, excluding initial indexing and model load. The original challenge ran on a shared workstation with some concurrent application checks. Human-reviewed correctness and independent entailment were unmeasured.

Run a new experiment using a fresh output path. The original results stay in `evaluation/results/`. Generation is opt-in and uses the configured provider. Choose implementation settings on development data before running held-out evaluation.

```powershell
uv run --frozen python evaluation/evaluate.py --split dev --output .cache/new-baseline-dev.json
$runtimeDir = Join-Path $PWD '.cache/llama' # Use the same directory as the launcher.
uv run --frozen python evaluation/evaluate.py --corpus challenge --split dev --generation --runtime-manifest "$runtimeDir/runtime.json" --output .cache/new-challenge-dev.json
```

## Security, storage and operational limits

- **Prompt and evidence.** Documents and questions are data. The model cannot execute tools or access secrets, databases, or shell commands through the application. A conservative filter skips overt injected instructions and refuses common secret-disclosure questions. Exact-source checking rejects fabricated aliases and quotes. A valid quote can still be misleading, irrelevant, incomplete or superseded. Prompt filters can miss attacks, and uploaded content can itself contain sensitive material. The UI displays source text and quotations as inert escaped text.
- **SQL and tools.** SQLGlot requires one SELECT over approved tables and functions. SQLite independently enforces URI read-only mode, `query_only`, an authorizer, disabled extensions, disabled trusted schema, and SQL/row limits. Results contain up to 100 rows, query text, a truncation flag and a query hash-derived evidence ID. A progress handler applies a one-second SQL execution budget. The graph has three stages, a recursion limit and a 120-second stage-boundary deadline. An active embedding or HTTP call can finish after that deadline. HTTPX applies phase timeouts and bounded attempts.
- **Ingestion and persistence.** Uploads enforce the configured file limit (10 MiB by default), multipart overhead limit, UTF-8/PDF checks, PDF page cap and a chunk-text cap. Path segments are stripped and the uploaded name never becomes a filesystem destination. PDFs are parsed locally and scanned images require external OCR. Original bytes are hashed and extracted text is persisted. SQLite writes and seed transactions roll back on failure; Chroma is repairable from canonical data. One backend worker and one Chroma writer per persistence path are supported. Canonical deletion precedes vector cleanup. [Chroma process constraints](https://cookbook.chromadb.dev/core/system_constraints/)
- **Credentials and errors.** Keep keys in process environment or the ignored `.env`. The backend sends a bearer credential in the HTTP header to the configured provider and keeps credentials out of prompt construction. Validation errors omit rejected input values. Normal API launches disable raw access logging and log request IDs, route templates, latency and status. Missing documents return 404, oversized multipart bodies 413, invalid input 422, and unavailable retrieval/index paths 503. Provider or output validation failures produce abstention and a warning. Runtime data, SQLite sidecars, caches, GGUF weights, runtime archives and local secrets are excluded from Git and Docker context; saved evaluation JSON remains eligible for Git.
- **Scope.** This is a local demonstration. The app has no application authentication, tenant isolation, OCR, or production load validation. Local services and data are accessible to processes/users with corresponding host access. BM25 materializes canonical text and recomputes its index. Chunk sizes and message budget are approximations for tokenizer limits. Review evidence before operational use.

## Verification and packaging

Local audit runs on 29 November 2026 used Windows x64 and CPython 3.12.12.

| Check | Result |
| --- | --- |
| Windows default suite | **76 passed**, five optional tests deselected. Covers upload/path handling, lifecycle/reconciliation, citation rejection, SQL permissions and limits, provider failure and Streamlit over real HTTP |
| Real CPU model suite | **2 passed** using pinned MiniLM and real Chroma/API integration |
| Real local LLM suite | **3 passed** using local Qwen, including citations, unsupported-answer abstention, malicious attachment, provider failure, combined reports, and SQLite/Chroma persistence across a backend process restart |
| Lock, wheel and compatibility | Frozen lock checked offline. Built a wheel, installed it non-editably into a fresh Python 3.12.12 environment from the frozen cache, and passed all 76 default tests. `uv pip check` found all 135 installed packages compatible |
| Ruff | Lint and format checks passed |
| Startup smoke | The pinned model list, API health and generation readiness, Streamlit page and Streamlit health returned HTTP 200. The model server omitted the allow-origin header for a foreign origin |
| GitHub Actions | **76 default tests passed on each host**, Windows and Ubuntu. The manual Ubuntu job passed **2 real CPU embedding tests**. [Windows/Ubuntu run](https://github.com/DakshMishra1/enterprise-ai-assistant/actions/runs/46299964077) · [Real CPU embedding job](https://github.com/DakshMishra1/enterprise-ai-assistant/actions/runs/46300028069/job/141462586467) |
| Docker | The Linux build installed 132 frozen packages, then the system drive filled during recursive ownership changes. The Dockerfile now assigns ownership only to writable directories. Compose configuration passed, and Docker Engine 29.9.3 was reachable during the publication audit. No completed project image or container was found. Rebuild, container execution, persistence and host LLM connectivity are unverified |
| Dependency advisory check | OSV matched only ChromaDB 1.5.9 after the upgrade to Transformers 5.10.1 and Hugging Face Hub 1.5.0. The rescan queried 137 distinct locked package versions. `uv pip check` passed for all 136 installed packages |

```powershell
uv run --frozen pytest -q
uv run --frozen pytest -m model -q
$env:EA_RUN_LIVE_LLM = '1'
uv run --frozen pytest -m live -q
uv run --frozen ruff check src tests frontend evaluation scripts
uv run --frozen ruff format --check src tests frontend evaluation scripts
uv build --wheel
uv pip check
```

Run live tests only with the local LLM configured and running. Historical verification artifacts retain their original counts and observations. [Application verification](evaluation/results/application-verification.json) · [Earlier verification](evaluation/results/final-verification.json)

### Run with Docker Desktop

Use the Linux engine. If a per-user installation is missing from the current terminal's PATH, add Docker's bin directory with `$env:Path = (Join-Path $env:LOCALAPPDATA 'Programs/DockerDesktop/resources/bin') + ';' + $env:Path`. Check free space on the drive holding Docker Desktop's disk image before building.

```powershell
$env:EA_LLM_ENABLED = 'false'
docker compose --env-file .env.example build
docker compose --env-file .env.example run --rm api enterprise-ai demo
docker compose --env-file .env.example up -d --wait
docker compose --env-file .env.example ps
```

Compose configures an unprivileged image user and publishes the [UI](http://127.0.0.1:8501) and [API health endpoint](http://127.0.0.1:8000/health) on loopback. Streamlit uses `http://api:8000` on the private Compose network. Separate named volumes hold runtime databases, the vector index and the model cache. Stop the services with `docker compose --env-file .env.example down` to preserve those volumes. The host llama.cpp endpoint remains loopback-only. Container health, service communication, persistence across recreation, and host LLM access remain unverified. The focused host regression suite passed 57 tests.

### Dependency advisory review

The 30 November 2026 review found four distinct ChromaDB CVEs across eight OSV records. Each affects the locked `chromadb==1.5.9`, the latest published PyPI release checked. The advisories list no fixed release. [ChromaDB release metadata](https://pypi.org/project/chromadb/1.5.9/) · [OSV batch API](https://google.github.io/osv.dev/post-v1-querybatch/)

| ChromaDB advisory | Affected range | Prerequisite |
| --- | --- | --- |
| [CVE-2026-45829](https://github.com/advisories/GHSA-f4j7-r4q5-qw2c) | 1.0.0–1.5.9 | A reachable Chroma HTTP server accepting unauthenticated collection creation and untrusted embedding model configuration |
| [CVE-2026-45830](https://github.com/advisories/GHSA-2wm9-hf6c-p5cr) | 0.4.17–1.5.9 | An authenticated Chroma server user able to request another tenant's collection |
| [CVE-2026-45831](https://github.com/advisories/GHSA-xph7-9rjv-w5fr) | 0.5.0–1.5.9 | A Chroma server using SimpleRBAC with action permissions that should be restricted to a tenant or collection |
| [CVE-2026-45833](https://github.com/advisories/GHSA-36p7-vc44-83pf) | 0.4.17–1.5.9 | An authenticated Chroma server user with collection-update permission and control of the embedding model configuration |

These server paths are absent from the supported deployment. FastAPI uses Chroma's embedded `PersistentClient` with `embedding_function=None` and passes vectors computed by the application. It exposes document and retrieval endpoints, with no interface for requester-supplied collection configuration. Keep Chroma embedded, protect the runtime directory and model cache from untrusted writers, and keep the application on loopback.

The old Transformers lock matched six distinct CVEs. The highest explicitly listed fix was 5.10.0, which PyPI yanked. The lock uses 5.10.1 and its required Hub 1.x dependency. The rescan returned zero matches for the new Transformers and Hub versions. [Transformers 5.10.1 metadata](https://pypi.org/project/transformers/5.10.1/)

| Transformers advisory | Reported affected versions and fix | Affected operation |
| --- | --- | --- |
| [CVE-2025-14929](https://osv.dev/vulnerability/PYSEC-2025-217) | Through 5.0.0rc0 in OSV, with no explicit fixed release in that record | X-CLIP conversion of an untrusted checkpoint |
| [CVE-2026-1839](https://github.com/advisories/GHSA-69w3-r845-3855) | Below 5.0.0rc3 in GHSA, fixed in 5.0.0rc3 | Trainer resume from an untrusted checkpoint with PyTorch below 2.6 |
| [CVE-2026-4372](https://github.com/advisories/GHSA-29pf-2h5f-8g72) | Below 5.3.0, fixed in 5.3.0 | Causal-LM loading from an untrusted model configuration |
| [CVE-2026-5241](https://github.com/advisories/GHSA-fgcw-684q-jj6r) | Below 5.5.0 in GHSA, fixed in 5.5.0 | LightGlue initialization with an untrusted model configuration |
| [CVE-2026-80047](https://github.com/advisories/GHSA-x9r9-c232-4q39) | 4.49.0–5.8.1, with no explicit fixed release in the GHSA record | Loading custom generation code from a remote model |
| [CVE-2026-9856](https://github.com/advisories/GHSA-xrqw-3rrv-vx5w) | Below 5.10.0, fixed in 5.10.0 | Exporting a pretrained tokenizer with untrusted chat-template names |

The app uses Transformers for inference with the pinned CPU MiniLM encoder. The model is loaded from the local snapshot with remote code disabled, and chat generation runs separately through llama.cpp. The application performs none of the training, model conversion, alternate model loading, custom generation, or export operations in the table. Load only trusted model snapshots if overriding the model configuration. The scan covered locked Python package versions. Container base-image packages and the standalone llama.cpp runtime were outside its scope.

After the upgrade, 76 default tests, two real CPU embedding tests, and three live local llama.cpp tests passed. A targeted before-and-after check with the cached pinned snapshot produced bit-identical vectors for 42 sample passages and six queries, plus identical dense top-five results for all six queries. The 16 historical evaluation JSON files retain their original bytes.

**Licensing.** The project source is MIT and original synthetic fixtures are CC0-1.0. Dependencies and models retain their upstream terms. PyMuPDF/MuPDF are AGPL or commercially licensed. Review those obligations before distributing a container with PyMuPDF. MiniLM is Apache-2.0 and llama.cpp is MIT. The pinned Qwen GGUF is licensed for non-commercial research or evaluation. Commercial model use requires a separate license. The repository excludes model weights. [Project license](LICENSE) · [Fixture provenance](data/provenance.json) · [PyMuPDF license](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright) · [MiniLM license](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/b12816/LICENSE) · [Qwen license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/7dabda4d13d513e3e842b20f0d435c732f172cbe/LICENSE)

## Resume bullets

- Built a local FastAPI and Streamlit assistant combining persistent SQLite/Chroma document search, CPU MiniLM embeddings, and GPU-backed Qwen quotation selection with source validation.
- Implemented bounded LangGraph report execution with allowlisted, read-only SQLite queries and explicit partial answers. Verified document and vector persistence across an actual backend restart.
- Evaluated a 25-document policy-conflict corpus. Dense retrieval achieved 100% Recall@3 on 30 answerable held-out cases and a 75% reference-match proxy across the original 40-question generation run, with quotation validation and unsupported-answer failures recorded.
