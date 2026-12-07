<div align="center">

# RagFlow

### Revision-Aware Hybrid Retrieval, Atomic Snapshot Isolation & Grounded Evidence Service for AgentFlow

Consume immutable document packages over HTTP from **[DocFlow](https://github.com/DenizEryilmaz/DocFlow)**, enrich chunks with section and table headers, resolve point-in-time (`as_of` / `current`) applicability *before* vector search, and serve token-budgeted **RetrievalPacks** and verified claims to **AgentFlow** — with zero raw PDF or OCR dependencies.

[![License](https://img.shields.io/badge/License-Apache_2.0-f59e0b.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12+-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.120+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid_RRF-dc244c.svg)](https://qdrant.tech/)
[![CI](https://github.com/DenizEryilmaz/RagFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/DenizEryilmaz/RagFlow/actions/workflows/ci.yml)

[Why RagFlow?](#why-ragflow) •
[Key Features](#key-features) •
[Architecture](#architecture) •
[Empirical Benchmarks & 8 GB Reality](#empirical-benchmarks--8-gb-reality) •
[Quick Start](#quick-start) •
[API & AgentFlow Toolset](#api--agentflow-toolset) •
[Project Structure](#project-structure) •
[Third-Party Licenses](#third-party-engine--model-licenses) •
[Roadmap](#roadmap)

</div>

---

## Why RagFlow?

Standard RAG pipelines suffer from three chronic failures when applied to evolving engineering manuals, legal statutes, and multi-step AI agents:

1. **Version Conflation:** Vector search retrieves high-similarity chunks from *superseded, draft, or wrong-date* revisions (our benchmark on 355 UK statutory versions measured a **93.33% wrong-version Top-1 rate** on unfiltered RAG).
2. **Double-LLM Waste in Agent Loops:** Calling an internal RAG summarization LLM on every tool step of an external agent wastes VRAM/latency and strips away exact table coordinates.
3. **Re-OCR Coupling:** Changing an embedding model or chunking strategy forces re-parsing thousands of PDFs.

**RagFlow** solves all three by decoupling retrieval from **[DocFlow](https://github.com/DenizEryilmaz/DocFlow)**'s immutable `docflow.package.v1` bundles and exposing two distinct consumption paths on top of atomic **`CorpusSnapshot`** views:
- **`POST /v1/retrieve` (Primary AgentFlow Path):** Zero internal LLM call — returns cross-encoder reranked, token-budgeted `RetrievalPack` blocks with physical page numbers, sub-page `bboxes`, `snapshot_id` pinning across multi-turn trajectories, and proxied page previews.
- **`POST /v1/answer` (Verified Q&A Path):** Grounded synthesis via deterministic extractive mode, local **Ollama** (`gemma4:e4b-it-qat`), or opt-in free-tier cloud (`public`-only egress guard, `$0.00` paid spend), verified against citation allowlists and exact `Decimal`/unit checks.

<details>
<summary><strong>Türkçe Özet için tıklayın</strong></summary>

<br />

**RagFlow**, **[DocFlow](https://github.com/DenizEryilmaz/DocFlow)** tarafından yayımlanan değişmez `docflow.package.v1` paketlerini (`manifest.json`, `elements.jsonl`, `chunks.jsonl`) yalnızca HTTP üzerinden tüketen, kendi hibrit arama indeksine alan ve **AgentFlow**'a kanıt paketleri sunan **Apache-2.0** lisanslı bağımsız bir RAG servisidir. Ham PDF ayrıştırma veya OCR bağımlılığı içermez; embedding modeli değiştiğinde DocFlow'da OCR tekrar çalıştırılmadan mevcut paketlerden indeks arka planda yeniden kurulur.

Arama öncesinde yetki (ACL), kapsam ve yürürlük tarihi (`current`, `as_of`, `revision`) filtrelemesi yapar; Türkçe/İngilizce BM25, `intfloat/multilingual-e5-small` (`query:` / `passage:` önekli) yoğun vektör, tam teknik kod eşleşmesi (`AX-200A != AX-200`) ve RRF birleştirmesini `mmarco-mMiniLMv2-L12-H384-v1` cross-encoder ile yeniden sıralar. AgentFlow çok adımlı görevlerde `snapshot_id` sabitleyerek tutarlı okuma yapar, `expand_citation` ile tablo komşularını genişletir ve `/v1/citations/{id}/preview` vekiliyle fiziksel kaynak sayfasını açar.

</details>

---

## Key Features

### DocFlow Sync, Quality Gate & Atomic Snapshots
- **Pure HTTP Package Ingestion (`DocFlowHttpConnector`):** Pulls `/v1/sources` and `/v1/packages` from DocFlow, verifying `schema_version == "docflow.package.v1"`, byte sizes, SHA-256 digests, record counts, and `chunk.element_ids` integrity.
- **Configurable Quality Gate (`quarantine` | `allow_flagged` | `block`):** Safely isolates `needs_review` packages (e.g., unreadable scans) from authoritative production corpora or admits them with explicit `operational_valid = false` warnings.
- **Immutable `CorpusSnapshot` & Zero-OCR Re-Indexing:** Vector writes never overwrite active packages in place. New snapshots swap atomically, forbid mixed embedding profiles (`MixedIndexProfileError`), reconcile deleted sources, and support `POST /v1/corpora/{id}/reindex` under new embedding profiles without re-running DocFlow OCR.

### Pre-Retrieval Applicability, Hybrid RRF & AgentFlow Toolset
- **Pre-Retrieval Revision & Scope Gate:** Enforces RBAC/classification ACLs, `required_scope_fields` (`needs_context`), and point-in-time `current` / `as_of` / `revision` rules *before* vector search. Equal-authority conflicts are evaluated on a fixed candidate pool (`>= 10`) so changing `top_k` (`1..20`) never hides a `conflict`.
- **Contextual Section & Table Enrichment:** Keeps verbatim `chunk.text` intact for exact quotes while enriching `search_text` with document title, `section_path`, and table `row_headers` / `col_headers`, paired with Qdrant Hybrid RRF (Dense + Sparse BM25 `Modifier.IDF` + suffix-preserving Exact-ID) and `CrossEncoderReranker`.
- **5 Stateless Read-Only AgentFlow Tools (`RagFlowToolset`):** `list_corpora`, `retrieve_evidence` (`snapshot_id` pinning + `max_context_tokens` budget), `expand_citation` (neighbor window + full `PackageElement` records), `compare_versions` (deterministic numeric/unit/clause diff), and `answer_verified`.
- **Zero-Hallucination & Prompt-Injection Hardening:** Untrusted evidence is isolated inside escaped `<untrusted_evidence>` delimiters; `verify_provider_claims` drops any claim lacking allowlisted `citation_ids` or stating unverified numbers/units; non-`public` documents are blocked from cloud egress.

---

## Architecture

```mermaid
flowchart LR
    DocFlow["DocFlow Packaging API<br/>(/v1/sources & /v1/packages)"] -->|HTTP + SHA-256 Verify| Sync["DocFlowHttpConnector<br/>& Quality Policy Gate"]
    Sync --> Enrich["Section & Table-Header Enricher<br/>(Verbatim quote preserved)"]
    Enrich --> Qdrant[("Qdrant Hybrid Index<br/>(E5 Dense + TR/EN BM25 + Exact-ID)")]
    Enrich --> Snap["Atomic CorpusSnapshot<br/>(source_package_map + profile_hash)"]
    Snap --> Gate["Pre-Retrieval Gate<br/>(ACL + Snapshot Pin + as_of / Scope)"]
    Qdrant --> Rerank["RRF + CrossEncoderReranker<br/>& top_k-Invariant Conflict Check"]
    Gate --> Rerank
    Rerank --> Pack["Token-Budgeted RetrievalPack<br/>(Sub-page bboxes & preview proxy)"]
    Pack -->|POST /v1/retrieve| AgentFlow["AgentFlow (RagFlowToolset)<br/>5 Stateless Read-Only Tools"]
    Pack -->|POST /v1/answer| Synth["Verified Answer Synthesis<br/>(Extractive / Local Ollama / Opt-In Free Cloud)"]
```

---

## Empirical Benchmarks & 8 GB Reality

Evaluated on real hardware (**Windows 11, 16 GB RAM, NVIDIA GeForce RTX 5060 8 GB VRAM**) across public multi-version and industrial benchmarks (`benchmarks/reports/`):

### 1. Point-in-Time `as_of` Version Isolation — `VersionRAG/VersionQA-Legal`
Evaluated across **96 UK statutory families, 355 dated versions, and 18,935 chunks** on 90 explicit point-in-time `as_of` queries (`"as in force on DD Month YYYY"`): ([report](./benchmarks/reports/versionqa_legal_as_of.json))

| Retrieval Strategy | Wrong-Version Top-1 Rate | Wrong-Version Top-5 Slot Rate | Correct-Version Hit@1 | Correct-Version Hit@5 |
|---|---:|---:|---:|---:|
| **Unfiltered RAG *(all 355 versions)* ** | `93.33%` *(84/90 wrong!)* | `94.00%` | `6.67%` | `20.00%` |
| **Pre-Retrieval `as_of` Resolver** | **`0.00%` *(0/90)* ** | **`0.00%`** | **`100.00%`** | **`100.00%`** |

### 2. Industrial Technical Manual Retrieval — `vidore/vidore_v3_industrial`
Evaluated on all **27 original public-release US Air Force technical PDFs (5,244 pages, 5,038 text-bearing pages, 283 human-verified English queries)** using the publisher's exact `corpus_page_map` and verified `query:`/`passage:` E5 prefixes on RTX 5060: ([report](./benchmarks/reports/vidore_v3_industrial.json))

| Retrieval Mode *(Page-Level Baseline)* | Hit@1 | Hit@5 | Hit@10 | Mean Recall@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| **BM25 (`tr-en-bm25-v1`)** | `43.11%` | `67.84%` | `73.50%` | `43.65%` | `0.5346` | `0.4484` |
| **Neural Dense (`intfloat/multilingual-e5-small`)** | `27.56%` | `52.65%` | `64.31%` | `28.80%` | `0.3836` | `0.2912` |
| **Hybrid BM25 + Neural E5 RRF *(RTX 5060)* ** | **`44.52%`** | **`68.55%`** | **`77.03%`** | `41.36%` | **`0.5460`** | `0.4351` |

### 3. Claim Verification, Hallucination Defense & Zero-Spend Cloud Guardrails
- **Citation & Numeric Verification:** `1.00` valid citation-ID enforcement and `1.00` exact `Decimal`/unit verification; adversarial prompt-injection payloads attempting to close `</untrusted_evidence>` or inject fabricated IDs/numbers (`777 bar` vs `12.5 bar`) are deterministically rejected. ([report](./benchmarks/reports/claim_verification_e4_e7.json))
- **Synthesis Cost & Privacy:** `$0.00` total paid cloud spend across all runs; offline/local by default (`extractive` + local Ollama `gemma4:e4b-it-qat`), with `internal`/`confidential` documents strictly blocked from cloud egress. ([report](./benchmarks/reports/synthesis_providers_e6.json))

> [!TIP]
> **Honest 8 GB VRAM & Architectural Reality Check:**
> - **Why sub-page `chunks.jsonl` matters:** In the page-level ViDoRe V3 baseline above, `multilingual-e5-small`'s 512-token window truncated dense multi-column aircraft manual pages (`Hit@5 = 52.65%` dense-only), and whole-page bounding boxes yielded `mean_page_bbox_iou_vs_human = 0.178–0.217` against tight human paragraph/table annotations. Consuming DocFlow's sub-page `chunks.jsonl` + `element_ids` `bboxes` in RagFlow keeps every chunk inside the 512-token window and returns element-level coordinates.
> - **8 GB GPU Co-Residency:** Because OCR/Docling lives out-of-process in **DocFlow**, RagFlow only holds `multilingual-e5-small` (~0.5 GB VRAM) + `mmarco-mMiniLMv2` reranker (~0.6 GB VRAM), leaving ~6+ GB free on an 8 GB RTX 5060 for local **Ollama** (`gemma4:e4b-it-qat`) or **AgentFlow**'s reasoning model.
> - **Current Storage Scope (v0.1.0):** Vector/BM25 storage supports both in-process hybrid search and live Qdrant (`QdrantHybridSearchIndex`), while corpus/snapshot/job metadata currently resides in-memory (`RagFlowService`) with PostgreSQL catalog persistence scheduled next.

---

## Quick Start

### 1. Install & Verify Standalone

```bash
git clone https://github.com/DenizEryilmaz/RagFlow.git
cd RagFlow

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"

# Optional neural embeddings & cross-encoder reranker:
# pip install -e ".[embeddings]"

# Static type check (0 errors across 28 source files) & unit/security/Qdrant tests
python -m mypy src --ignore-missing-imports
python -m pytest tests -v
```

### 2. Run Alongside DocFlow (`127.0.0.1:14000` → `127.0.0.1:14100`)

Start **[DocFlow](https://github.com/DenizEryilmaz/DocFlow)** on port `14000`, then start RagFlow on port `14100`:

```bash
RAGFLOW_LOCAL_DEV=1 uvicorn ragflow.api.app:app --host 127.0.0.1 --port 14100
```

Or launch the isolated Docker Compose stack (PostgreSQL `15433`, Qdrant `16334`, RagFlow API `14100` — zero port conflicts with DocFlow):

```bash
docker compose up --build
```

### 3. Consume from AgentFlow (`RagFlowToolset`)

```python
from ragflow.integrations.agentflow_tools import RagFlowToolset
from ragflow.integrations.client import RagFlowClient

async with RagFlowClient(
    base_url="http://127.0.0.1:14100",
    bearer_token="dev-tenant-a-reader",
) as client:
    tools = RagFlowToolset(client)
    corpora = await tools.list_corpora()
    cid = corpora[0]["corpus_id"]
    snap_id = corpora[0]["active_snapshot_id"]

    # Pin snapshot_id across multi-step agent turns for point-in-time consistency
    pack = await tools.retrieve_evidence(
        corpus_id=cid,
        query="AX-200A Rulman Bakım Aralığı kaç saat?",
        snapshot_id=snap_id,
        max_context_tokens=1200,
    )
    if pack["status"] == "ok":
        expanded = await tools.expand_citation(citation_id=pack["citations"][0]["citation_id"], window=1)
```

---

## API & AgentFlow Toolset

RagFlow exposes 13 HTTP paths ([OpenAPI v1 spec](./docs/openapi.v1.json)) with RFC 9457 `application/problem+json` error envelopes:

| HTTP Operation | Role | Purpose |
|---|---|---|
| `POST /v1/corpora` | `rag:admin` | Register corpus, DocFlow source URL, `quality_policy`, `required_scope_fields` & `IndexProfile` (`Idempotency-Key`) |
| `GET /v1/corpora` | `rag:read` | List authorized corpora and their active `snapshot_id` |
| `POST /v1/corpora/{corpus_id}/sync-jobs` | `rag:write` | Pull new/updated packages from DocFlow, verify SHA-256, quarantine `needs_review` & reconcile deletions (`202 Accepted`) |
| `GET /v1/sync-jobs/{job_id}` | `rag:read` | Inspect sync status, imported/quarantined counts & produced `snapshot_id` |
| `GET /v1/corpora/{corpus_id}/snapshots/{snapshot_id}` | `rag:read` | Inspect immutable `source_package_map` and `index_profile_hash` |
| `POST /v1/corpora/{corpus_id}/reindex` | `rag:admin` | Rebuild index under a new `IndexProfile` from cached packages **without re-running DocFlow OCR** |
| `DELETE /v1/corpora/{corpus_id}/sources/{source_id}` | `rag:write` | Remove source, publish new `CorpusSnapshot` & invalidate caches (`204 No Content`) |
| `POST /v1/retrieve` | `rag:read` | **Primary AgentFlow route:** zero-LLM, token-budgeted `RetrievalPack` + sub-page `bboxes` |
| `GET /v1/citations/{citation_id}` | `rag:read` | Expand citation into full `PackageElement` records, table headers & neighbor chunks |
| `GET /v1/citations/{citation_id}/preview` | `rag:read` | Authorized `image/png` proxy to DocFlow's physical source page preview |
| `POST /v1/compare` | `rag:read` | Structural, textual, and `Decimal`/unit diff between two synced packages |
| `POST /v1/answer` | `rag:read` | Grounded synthesis (`extractive` \| `ollama_local` \| `gemini_free` \| `groq_free`) with verified `claims` |

---

## Project Structure

```text
RagFlow/
├── src/ragflow/
│   ├── api/app.py                      # FastAPI v1 routes, Idempotency-Key & RFC 9457 problem+json
│   ├── core/                           # Canonical SHA-256 JSON, identifier/Decimal normalizer & redacted OTel tracer
│   ├── domain/                         # Corpus, CorpusSnapshot, RetrievalPack, Citation, RBAC ACL & revision resolver
│   ├── integrations/
│   │   ├── client.py                   # Typed async RagFlowClient
│   │   └── agentflow_tools.py          # 5 stateless read-only tools (RagFlowToolset) for AgentFlow
│   ├── providers/                      # Prompt-injection defense, response cache, local Ollama & opt-in Gemini/Groq
│   ├── retrieval/                      # Multilingual E5 embedder, TR/EN BM25 + Qdrant RRF, CrossEncoder & context budgeter
│   ├── sync/docflow_sync.py            # Pure HTTP DocFlow package connector, SHA-256 verifier & section/table enricher
│   └── service.py                      # RagFlowService (snapshots, top_k-invariant conflict check, retrieve, compare, answer)
├── scripts/export_openapi.py           # OpenAPI 3.1 schema exporter
├── benchmarks/reports/                 # Real ViDoRe V3, VersionQA-Legal & claim-verification benchmark JSON reports
├── tests/                              # Unit, security (prompt injection & egress), Qdrant & cross-service contract tests
├── docs/openapi.v1.json                # Generated OpenAPI 3.1 contract
├── compose.yaml                        # Isolated PostgreSQL (15433) + Qdrant (16334) + RagFlow API (14100)
└── LICENSE                             # Apache License 2.0
```

---

## Third-Party Engine & Model Licenses

RagFlow is licensed under the **Apache License 2.0** ([LICENSE](./LICENSE)) and contains **zero** AGPL/GPL dependencies or bundled model weights:

| Component | Integration Mode | License | Notes |
|---|---|---|---|
| **RagFlow** *(this repo)* | Core retrieval & evidence service | **Apache-2.0** | Permissive open source |
| **Qdrant & `qdrant-client`** | Vector & sparse BM25 index | **Apache-2.0** | Local memory or Docker server |
| **FastAPI / Pydantic / HTTPX / NumPy** | Core Python runtime | **MIT / BSD** | Permissive open source |
| **`sentence-transformers`** *(optional)* | Local embedding & reranker loader | **Apache-2.0** | Installed via `.[embeddings]` |
| **`intfloat/multilingual-e5-small`** | Embedding weights *(user-downloaded)* | **MIT** | Commercial & open-source friendly |
| **`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`** | Reranker weights *(user-downloaded)* | **Apache-2.0 / MIT** | Verify Hugging Face model card |
| **Ollama** (`gemma4:e4b-it-qat`) | External local HTTP LLM *(optional)* | **MIT** *(server)* / Gemma Terms *(weights)* | Review Gemma Terms of Use for weights |

---

## Roadmap

- [x] Pure HTTP `docflow.package.v1` sync connector with SHA-256 & element-link verification
- [x] Section/table-header contextual chunk enrichment & Qdrant Hybrid RRF
- [x] Atomic `CorpusSnapshot` isolation, zero-OCR re-indexing & `top_k`-invariant conflict detection
- [x] 5 stateless read-only **AgentFlow** tools (`RagFlowToolset`) + proxied source page previews
- [ ] PostgreSQL-backed persistent `corpora`, `sync_jobs`, and `corpus_snapshots` catalog store
- [ ] Sub-page `chunks.jsonl` + `CrossEncoderReranker` full comparative benchmark on **ViDoRe V3 Industrial**
- [ ] Direct **AgentFlow** multi-agent orchestration integration & live latency/VRAM telemetry dashboard

---

## Contributing

1. Fork the repository and create a feature branch (`git checkout -b feat/my-improvement`).
2. Run static type checks and tests (`python -m mypy src --ignore-missing-imports && python -m pytest tests -v`).
3. Regenerate OpenAPI if routes changed (`python scripts/export_openapi.py`) and open a Pull Request.

---

## License

Copyright © 2026 **Deniz Eryilmaz**.  
Licensed under the **Apache License, Version 2.0** — see the [LICENSE](./LICENSE) file for full details.
