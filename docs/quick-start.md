# RagFlow quick start

[Back to RagFlow](../README.md) · [OpenAPI specification](./openapi.v1.json)

## Run the demo

### 1. Start DocFlow and RagFlow

Start the [seeded DocFlow demo](https://github.com/DenizEryilmaz/DocFlow/blob/main/docs/quick-start.md) on port `14000`. In a separate terminal with **Python 3.12+**, run the following.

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

## Optional local answers with Ollama

The standard demo runs in extractive mode. To generate an answer using a local LLM, start [Ollama](https://ollama.com/) on the same machine and download a local model. This example uses [Gemma 4 E4B](https://ollama.com/library/gemma4:e4b-it-qat).

```powershell
ollama pull gemma4:e4b-it-qat
```

If Ollama is not already running, run `ollama serve` in a separate terminal before pulling the model. The initial download requires internet access.

With the RagFlow virtual environment active, save this as `ragflow_local.py` in the RagFlow checkout.

```python
from ragflow.api.app import create_app
from ragflow.providers.ollama import OllamaAnswerProvider
from ragflow.service import RagFlowService

provider = OllamaAnswerProvider(
    base_url="http://127.0.0.1:11434",
    model_id="gemma4:e4b-it-qat",
    timeout_sec=120,
)
app = create_app(service=RagFlowService(providers={provider.provider_name: provider}))
```

Start this app in place of the standard RagFlow server. If the standard server is running, stop it first so the port is free.

```powershell
$env:RAGFLOW_LOCAL_DEV = "1"
python -m uvicorn ragflow_local:app --host 127.0.0.1 --port 14100
```

Run [sync and retrieve evidence](#2-sync-and-retrieve-evidence) again to populate the new process. Then send an answer request from that same terminal.

```powershell
$answer = Invoke-RestMethod "$ragFlow/v1/answer" -Method Post -Headers $ragHeaders `
    -ContentType "application/json; charset=utf-8" -TimeoutSec 130 -Body (@{
        corpus_id = $corpus.corpus_id
        snapshot_id = $job.produced_snapshot_id
        query = "EL-330 kisa devre kesme akimi kac kA?"
        provider = "ollama_local"
        top_k = 3
    } | ConvertTo-Json)
$answer | Select-Object status, provider_id, model_id
$answer.claims | Format-Table text, evidence_ids -Wrap
```

The provider sends the query and retrieved excerpts to the local Ollama endpoint. Check generated values against the cited page.

## Retrieval

| Request | What it returns |
| --- | --- |
| `mode: "current"` | Passages from currently applicable documents in the selected snapshot |
| `mode: "as_of"` with `effective_date` | Evidence filtered against the supplied date |
| `mode: "revision"` with `revision_label` | Evidence scoped to a named revision |
| `POST /v1/compare` with two package IDs | Changes between two imported packages |
| `POST /v1/answer` | An extractive answer by default, with source evidence |

Revision and applicability filters use metadata supplied with the DocFlow packages. An explicit `snapshot_id` selects the indexed set of packages for the request.

## Validation

Run `python -m pip install -e ".[dev]"` followed by `python -m pytest`. The [cross-service contract test](../tests/contract/test_agentflow_consumer.py) exercises DocFlow sync, citation previews, version filtering, and the AgentFlow adapter. To include it, place the DocFlow checkout beside RagFlow in a folder named `docflow` and install DocFlow with its `.[dev]` extras into the same environment.

The current RagFlow API has an [independent retrieval benchmark](../benchmarks/run_retrieval_api.py). It measures `/v1/retrieve` through the FastAPI ASGI interface with the local hybrid index. DocFlow creates the synthetic packages before the timed queries. The benchmark checks top-1 revision and answer text, citation bounding boxes, abstention for a missing document family, and denial of access from a different tenant.

| Corpus | Queries per pass | First request p50 / p95 | Cached p50 / p95 | Correct top-1 with bbox |
| --- | ---: | ---: | ---: | ---: |
| [30 families, 60 packages](../benchmarks/reports/retrieval_api_30_families.json) | 60 | 1.267 / 1.937 ms | 0.542 / 0.776 ms | 60 / 60 |
| [100 families, 200 packages](../benchmarks/reports/retrieval_api_100_families.json) | 200 | 1.257 / 1.686 ms | 0.504 / 0.603 ms | 200 / 200 |

Each family contains two text PDFs with date ranges and distinct numeric evidence. Queries supply a family filter and alternate between current and historical lookup. The timings describe sequential in-process requests with a hash embedder and BM25. Network transport, Qdrant, OCR, model inference, throughput under concurrent clients, and production accuracy require separate measurements. The [earlier reports](../benchmarks/reports/) also retain the original DocFlow experiments on VersionQA-Legal and ViDoRe V3 Industrial.

With RagFlow and DocFlow installed in the same environment, reproduce the current API measurement from the RagFlow root:

```powershell
python benchmarks/run_retrieval_api.py --families 100 --output benchmarks/local-retrieval-api.json
```

## Deployment Settings

The default API uses an in-process index. A Qdrant adapter is available for an explicitly configured service. Before exposing the API beyond localhost, configure `RAGFLOW_TOKENS_FILE` and set `RAGFLOW_LOCAL_DEV=0`.
