<div align="center">

# RagFlow

**Local evidence retrieval and answers on GPU or CPU**

Search [DocFlow](https://github.com/DenizEryilmaz/DocFlow) packages and trace each result to its PDF, page, and coordinates. The default setup runs on CPU. Optional neural search can use CUDA, and Ollama can generate answers with a local LLM on GPU or CPU.

[![License](https://img.shields.io/badge/License-Apache_2.0-f59e0b.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg?logo=python&logoColor=white)](./pyproject.toml)
[![CI](https://github.com/DenizEryilmaz/RagFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/DenizEryilmaz/RagFlow/actions/workflows/ci.yml)

[Quick Start](./docs/quick-start.md) · [Architecture](#architecture) · [Local LLM](#local-llm) · [API benchmark](#retrieval-api-benchmark) · [OpenAPI](./docs/openapi.v1.json)

</div>

## What RagFlow does

- **Syncs prepared documents.** Checks package digests and publishes a corpus snapshot. Packages marked for review are quarantined by default.
- **Retrieves within the requested scope.** Hybrid search combines text and dense retrieval. Revision metadata enables current, historical, and named-revision queries.
- **Returns evidence that clients can open.** Results include context passages, quotes, page numbers, and available coordinates. [RagFlowToolset](./src/ragflow/integrations/agentflow_tools.py) exposes retrieval, citation expansion, version comparison, and answering to agent runtimes.

## Architecture

```mermaid
flowchart LR
    A["DocFlow packages"] -->|"HTTP"| B["Package verification and sync"]
    B --> C["Corpus snapshot and index"]
    C --> D["Hybrid retrieval"]
    D --> E["Evidence and page citations"]
    E --> F["API clients / AgentFlow"]
    E --> G["Extractive answer"]
    E --> H["Ollama · optional local LLM"]
    G --> F
    H --> F
```

## Local LLM

Retrieval and the default extractive answer mode run without a generative model. For generated answers, an explicitly configured Ollama provider receives the query and retrieved passages on the local Ollama server. The local workflow needs no hosted API key. [Ollama setup](./docs/quick-start.md#optional-local-answers-with-ollama)

<details>
<summary>Türkçe özet</summary>

RagFlow, DocFlow paketlerini indeksleyip kaynak sayfasına dönebilen alıntılar üretir. Varsayılan akış CPU’da çalışır. Sinirsel arama etkinleştirildiğinde CUDA kullanılabilir. Ollama ile yerel LLM yanıtları GPU veya CPU üzerinde üretilebilir.

</details>

## Retrieval API benchmark

The benchmark sends current and historical requests to `POST /v1/retrieve`. Each result is checked for the expected revision, quoted value, and page coordinates.

| Synthetic corpus | Queries per pass | Correct top-1 with coordinates | First request p95 | Cached p95 |
| --- | ---: | ---: | ---: | ---: |
| [30 families / 60 PDFs](./benchmarks/reports/retrieval_api_30_families.json) | 60 | 60 / 60 | 1.94 ms | 0.78 ms |
| [100 families / 200 PDFs](./benchmarks/reports/retrieval_api_100_families.json) | 200 | 200 / 200 | 1.69 ms | 0.60 ms |

These are sequential in-process ASGI requests with a family filter and the local hybrid index. See the method for scope, isolation checks, and comparison with earlier retrieval experiments. [Method and reproduction](./docs/quick-start.md#validation)

## Documentation

- [Quick start](./docs/quick-start.md) for the local demo, evidence retrieval, page previews, and Ollama configuration.
- [OpenAPI specification](./docs/openapi.v1.json) and [Python HTTP client](./src/ragflow/integrations/client.py) for integration.
- [Validation and API benchmark](./docs/quick-start.md#validation) for cross-service tests, current and historical retrieval, citation checks, and earlier DocFlow experiments.

The default API keeps the corpus catalog and index in memory. A restart clears both.

## License

Apache 2.0. See the [repository license](./LICENSE).
