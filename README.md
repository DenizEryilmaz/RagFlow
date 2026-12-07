<div align="center">

# RagFlow

**Evidence retrieval for document packages**

Index [DocFlow](https://github.com/DenizEryilmaz/DocFlow) packages and return passages that point back to the source PDF, page, and coordinates. Query a collection as it stands today or filter by revision and effective date.

[![License](https://img.shields.io/badge/License-Apache_2.0-f59e0b.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg?logo=python&logoColor=white)](./pyproject.toml)
[![CI](https://github.com/DenizEryilmaz/RagFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/DenizEryilmaz/RagFlow/actions/workflows/ci.yml)

[Quick Start](#quick-start) · [Retrieval](#retrieval) · [API](#api) · [AgentFlow](#agentflow-integration) · [Validation](#validation)

</div>

## What RagFlow does

- **Syncs prepared documents.** Downloads DocFlow packages over HTTP, checks SHA-256 digests and element links, and publishes a snapshot of the corpus. Packages marked `needs_review` are quarantined by default.
- **Finds evidence within the requested scope.** Combines text and dense retrieval. When packages carry revision metadata, the request can select the current revision, a revision effective on a date, or a named revision.
- **Keeps results traceable.** A retrieval result includes context blocks under a token budget and citations with filenames, physical page numbers, quotes, and available bounding boxes. Citations can be expanded or opened as page previews.

```mermaid
flowchart LR
    A["DocFlow packages"] -->|"HTTP + SHA-256 verification"| B["Sync and quality checks"]
    B --> C["Corpus snapshot and index"]
    D["Query + scope"] --> E["Hybrid retrieval"]
    C --> E
    E --> F["Context blocks + citations"]
    F --> G["API clients / AgentFlow tools"]
```

<details>
<summary>Türkçe özet</summary>

RagFlow, DocFlow’un hazırladığı paketleri alır, doğrular ve sorgulanabilir bir belge koleksiyonuna dönüştürür. Sonuçla birlikte dosya adı, fiziksel sayfa ve mevcut koordinatları verir. Paketlerde revizyon bilgisi varsa belirli bir tarihte geçerli sürüm üzerinden de arama yapılabilir.

</details>

## Quick Start

### 1. Start DocFlow and RagFlow

Start the [seeded DocFlow demo](https://github.com/DenizEryilmaz/DocFlow#quick-start) on port `14000`. In a separate terminal with **Python 3.12+**, run the following.

```powershell
git clone https://github.com/DenizEryilmaz/RagFlow.git
cd RagFlow
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
$env:RAGFLOW_LOCAL_DEV = "1"
python -m uvicorn ragflow.api.app:app --host 127.0.0.1 --port 14100
```

On Linux or macOS, use `source .venv/bin/activate` and `export RAGFLOW_LOCAL_DEV=1`. Open [Swagger UI](http://127.0.0.1:14100/docs). This quick start uses the CPU baseline with an in-process index.

### 2. Sync and retrieve evidence

These PowerShell commands create a corpus, sync the demo packages, and search the resulting snapshot. Run them in a third terminal while both services are running.

```powershell
$ragFlow = "http://127.0.0.1:14100"
$ragHeaders = @{ Authorization = "Bearer dev-tenant-a-admin" }
$corpus = Invoke-RestMethod "$ragFlow/v1/corpora" -Method Post -ContentType "application/json" `
    -Headers ($ragHeaders + @{ "Idempotency-Key" = "demo-corpus" }) -Body (@{
        code = "technical-demo"
        title = "Technical manuals"
        docflow_base_url = "http://127.0.0.1:14000"
    } | ConvertTo-Json)

$job = Invoke-RestMethod "$ragFlow/v1/corpora/$($corpus.corpus_id)/sync-jobs" `
    -Method Post -ContentType "application/json" `
    -Headers ($ragHeaders + @{ "Idempotency-Key" = [guid]::NewGuid().ToString() }) -Body "{}"
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    $job = Invoke-RestMethod "$ragFlow/v1/sync-jobs/$($job.job_id)" -Headers $ragHeaders
    if ($job.status -notin "queued", "running") { break }
    Start-Sleep -Seconds 1
}
if ($job.status -ne "succeeded") { throw "Sync status: $($job.status) $($job.error_detail)" }

$result = Invoke-RestMethod "$ragFlow/v1/retrieve" -Method Post -Headers $ragHeaders `
    -ContentType "application/json; charset=utf-8" -Body (@{
        corpus_id = $corpus.corpus_id
        snapshot_id = $job.produced_snapshot_id
        query = "EL-330 Kısa Devre Kesme Akımı"
        top_k = 3
    } | ConvertTo-Json)
$result.citations | Format-Table filename, page_number, quote -Wrap
```

Each result includes a `preview_url`. Download a cited page with the same bearer token.

```powershell
$previewUrl = $result.citations[0].preview_url
Invoke-WebRequest "$ragFlow$previewUrl" -Headers $ragHeaders -OutFile "citation.png"
```

## Retrieval

| Request | What it returns |
| --- | --- |
| `mode: "current"` | Passages from currently applicable documents in the selected snapshot |
| `mode: "as_of"` with `effective_date` | Evidence filtered against the supplied date |
| `mode: "revision"` with `revision_label` | Evidence scoped to a named revision |
| `POST /v1/compare` with two package IDs | Changes between two imported packages |
| `POST /v1/answer` | An extractive answer by default, with source evidence |

Revision and applicability filters use metadata supplied with the DocFlow packages. An explicit `snapshot_id` selects the indexed set of packages for the request.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/corpora` | Create a corpus and set its DocFlow URL |
| `GET /v1/corpora` | List accessible corpora and active snapshots |
| `POST /v1/corpora/{corpus_id}/sync-jobs` | Pull and verify DocFlow packages |
| `GET /v1/sync-jobs/{job_id}` | Check sync status and get the resulting snapshot ID |
| `POST /v1/retrieve` | Retrieve passages, context blocks, and citations |
| `GET /v1/citations/{citation_id}` | Expand a citation with linked elements and nearby chunks |
| `GET /v1/citations/{citation_id}/preview` | Fetch the cited page as a PNG |
| `POST /v1/corpora/{corpus_id}/reindex` | Rebuild the index from imported packages |

[OpenAPI specification](./docs/openapi.v1.json) · [Python HTTP client](./src/ragflow/integrations/client.py)

## AgentFlow Integration

[RagFlowToolset](./src/ragflow/integrations/agentflow_tools.py) wraps the HTTP client with five read-only methods for an agent runtime. `list_corpora` discovers collections, `retrieve_evidence` finds passages, `expand_citation` opens their context, `compare_versions` checks for changes, and `answer_verified` requests an evidence-backed answer.

## Validation

Run `python -m pip install -e ".[dev]"` followed by `python -m pytest`. The [cross-service contract test](./tests/contract/test_agentflow_consumer.py) exercises DocFlow sync, citation previews, version filtering, and the AgentFlow adapter. To include it, place the DocFlow checkout beside RagFlow in a folder named `docflow` and install DocFlow with its `.[dev]` extras into the same environment.

The [benchmark reports](./benchmarks/reports/) preserve earlier DocFlow retrieval experiments on VersionQA-Legal and ViDoRe V3 Industrial, along with claim-verification and provider experiments. They describe those original runs. Current RagFlow API and deployment performance still need a dedicated benchmark.

## Development Status

The default service uses an in-memory index and catalog. A restart clears corpora, snapshots, and jobs. A Qdrant adapter is available for an explicitly configured service, and the Compose environment does not yet wire it into the default API. Provider-generated numbers and units should be checked against the cited passage.

Before exposing the API beyond localhost, configure an explicit `RAGFLOW_TOKENS_FILE` and set `RAGFLOW_LOCAL_DEV=0`.

## License

Apache 2.0. See the [repository license](./LICENSE).
