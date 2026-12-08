"""Measure the current RagFlow retrieval API with synthetic, revisioned PDF packages."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import statistics
import tempfile
from time import perf_counter

import fitz
import httpx

from docflow.api.app import create_app as create_docflow_app
from docflow.integrations.client import DocFlowClient
from docflow.packaging.service import SourcePackageService
from ragflow.api.app import create_app as create_ragflow_app
from ragflow.retrieval.hybrid import CharNgramHashEmbedder, HybridSearchIndex
from ragflow.service import RagFlowService

TOKEN = "dev-tenant-a-admin"


def make_pdf(code: str, interval: int) -> bytes:
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 84), f"Equipment {code} maintenance specification", fontsize=14)
        page.insert_text((72, 113), f"{code} maintenance interval: {interval} hours", fontsize=12)
        return pdf.tobytes()


async def run(families: int, root: Path) -> dict:
    packages = SourcePackageService(storage_dir=root / "packages")
    doc_app = create_docflow_app(package_service=packages)
    doc_transport = httpx.ASGITransport(app=doc_app)
    cases = []
    async with DocFlowClient(base_url="http://docflow.benchmark", bearer_token=TOKEN, transport=doc_transport) as doc:
        for i in range(families):
            code = f"PUMP-{i:04}"
            for label, starts, ends, value in (("R1", "2024-01-01", "2025-01-01", 301 + i), ("R2", "2025-01-01", None, 701 + i)):
                revision = {"family_code": code, "revision_label": label, "status": "approved", "valid_from": starts}
                if ends is not None:
                    revision["valid_to"] = ends
                src = await doc.upload_source(
                    filename=f"{code}-{label}.pdf", content=make_pdf(code, value),
                    metadata={"revision_metadata": revision},
                )
                job = await doc.create_processing_job(src.source_id, profile="fast")
                done = packages.execute_job(job.job_id)
                if not done.package_id:
                    raise RuntimeError(f"DocFlow could not package {code}-{label}")
                args = {"query": f"What is the maintenance interval of {code}?", "scope": {"family_code": code}, "top_k": 3}
                if label == "R1":
                    args.update(mode="as_of", effective_date="2024-06-01")
                cases.append((args, label, f"{value} hours"))

    svc = RagFlowService(docflow_token=TOKEN, docflow_transport=doc_transport,
                         index_factory=lambda _: HybridSearchIndex(embedder=CharNgramHashEmbedder()))
    app = create_ragflow_app(service=svc)
    auth = {"Authorization": f"Bearer {TOKEN}"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ragflow.benchmark", headers=auth) as client:
        corpus = (await client.post(
            "/v1/corpora", headers={"Idempotency-Key": "benchmark-corpus"},
            json={"code": "independent-retrieval-api", "title": "Independent retrieval benchmark", "docflow_base_url": "http://docflow.benchmark"},
        )).raise_for_status().json()
        cid = corpus["corpus_id"]
        start = perf_counter()
        job = (await client.post(f"/v1/corpora/{cid}/sync-jobs", headers={"Idempotency-Key": "benchmark-sync"}, json={})).raise_for_status().json()
        synced = (await client.get(f"/v1/sync-jobs/{job['job_id']}")).raise_for_status().json()
        if synced["status"] != "succeeded" or synced["imported_packages"] != families * 2:
            raise RuntimeError(f"Index sync did not import all expected packages: {synced}")
        sync_ms = (perf_counter() - start) * 1000
        snapshot = synced["produced_snapshot_id"]
        samples = []
        for mode in ("first_request", "cached_request"):
            for args, label, expected_quote in cases:
                start = perf_counter()
                result = await client.post("/v1/retrieve", json={"corpus_id": cid, "snapshot_id": snapshot, **args})
                elapsed_ms = (perf_counter() - start) * 1000
                body = result.raise_for_status().json()
                citations = body["citations"]
                top = citations[0] if citations else {}
                samples.append({
                    "pass": mode, "family": args["scope"]["family_code"], "expected_revision": label,
                    "ms": round(elapsed_ms, 3), "status": body["status"],
                    "correct_top1": top.get("revision_label") == label and expected_quote in top.get("quote", ""),
                    "has_bbox": bool(top.get("bboxes")),
                })

        empty = (await client.post("/v1/retrieve", json={"corpus_id": cid, "query": "Missing specification", "scope": {"family_code": "UNKNOWN-0000"}})).raise_for_status().json()
        foreign = await client.post("/v1/retrieve", headers={"Authorization": "Bearer dev-tenant-b-admin"},
                                    json={"corpus_id": cid, "query": "Read another tenant's corpus"})

    groups = {}
    for mode in ("first_request", "cached_request"):
        subset = [sample for sample in samples if sample["pass"] == mode]
        times = sorted(sample["ms"] for sample in subset)
        groups[mode] = {
            "queries": len(subset), "p50_ms": round(statistics.median(times), 3),
            "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
            "top1_correct": sum(sample["correct_top1"] for sample in subset),
            "top1_with_bbox": sum(sample["has_bbox"] for sample in subset),
        }
    return {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "execution": "FastAPI ASGI transport, local hybrid index, synthetic text PDFs, no LLM",
        "families": families, "packages": families * 2, "sync_ms": round(sync_ms, 3),
        "groups": groups, "unknown_family_status": empty["status"], "foreign_tenant_http_status": foreign.status_code,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.families < 2:
        parser.error("--families must be at least 2")
    with tempfile.TemporaryDirectory(prefix="ragflow-api-benchmark-") as tmp:
        result = asyncio.run(run(args.families, Path(tmp)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result["groups"], indent=2))
    if any(group["top1_correct"] != group["queries"] or group["top1_with_bbox"] != group["queries"] for group in result["groups"].values()):
        raise SystemExit(1)
    if result["unknown_family_status"] != "insufficient_evidence" or result["foreign_tenant_http_status"] not in (403, 404):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
