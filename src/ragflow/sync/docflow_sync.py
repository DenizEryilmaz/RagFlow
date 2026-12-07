"""Pure HTTP connector pulling immutable `docflow.package.v1` packages from DocFlow into RagFlow."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any
from uuid import UUID

import httpx

from ragflow.core.canonical import extract_identifiers, sha256_bytes
from ragflow.domain.models import BoundingBox, EvidenceElement, TableCellData

EXPECTED_PACKAGE_SCHEMA = "docflow.package.v1"


class DocFlowSyncError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class VerifiedDocFlowPackage:
    package_id: UUID
    source_id: UUID
    filename: str
    classification: str
    source_sha256: str
    quality_status: str
    page_count: int
    revision_metadata: dict[str, Any] | None
    manifest_raw: dict[str, Any]
    elements_raw: list[dict[str, Any]]
    chunks_raw: list[dict[str, Any]]
    enriched_elements: list[EvidenceElement]
    chunk_by_element_id: dict[UUID, dict[str, Any]]
    element_bboxes_by_chunk: dict[str, list[BoundingBox]]
    printed_label_by_page: dict[int, str | None]


def enrich_chunk_search_text(
    *,
    filename: str,
    chunk_text: str,
    section_path: list[str],
    linked_elements: list[dict[str, Any]],
) -> str:
    """Build enriched search_text with document title, section path, and table headers while preserving verbatim quote."""
    parts: list[str] = []
    if filename:
        parts.append(f"[{filename}]")
    if section_path:
        parts.append(" > ".join(section_path))
    table_headers: list[str] = []
    for el in linked_elements:
        tc = el.get("table_cell")
        if isinstance(tc, dict):
            col_h = " / ".join(tc.get("col_headers") or [])
            row_h = " / ".join(tc.get("row_headers") or [])
            hdr = " | ".join(x for x in (row_h, col_h) if x)
            if hdr and hdr not in table_headers:
                table_headers.append(hdr)
    if table_headers:
        parts.append(f"Table({'; '.join(table_headers)})")
    parts.append(chunk_text)
    return " — ".join(parts)


class DocFlowHttpConnector:
    """Talks to DocFlow strictly over HTTP `/v1/sources` and `/v1/packages`."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:14000",
        bearer_token: str,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.bearer_token = bearer_token
        self.transport = transport
        self.timeout = timeout

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self.transport,
            headers={"Authorization": f"Bearer {self.bearer_token}"},
        )

    async def list_all_sources(self, *, page_size: int = 100) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        offset = 0
        async with self._client() as client:
            while True:
                resp = await client.get(f"/v1/sources?limit={page_size}&offset={offset}")
                if not resp.is_success:
                    raise DocFlowSyncError("DOCFLOW_LIST_FAILED", f"HTTP {resp.status_code}: {resp.text}")
                body = resp.json()
                sources.extend(body.get("items") or [])
                if not body.get("has_more"):
                    break
                offset += page_size
        return sources

    async def get_source(self, source_id: UUID) -> dict[str, Any] | None:
        async with self._client() as client:
            resp = await client.get(f"/v1/sources/{source_id}")
            if resp.status_code == 404:
                return None
            if not resp.is_success:
                raise DocFlowSyncError("DOCFLOW_SOURCE_ERROR", f"HTTP {resp.status_code}: {resp.text}")
            return dict(resp.json())

    async def fetch_page_preview(self, source_id: UUID, page_number: int) -> bytes:
        async with self._client() as client:
            resp = await client.get(f"/v1/sources/{source_id}/pages/{page_number}/preview")
            if resp.status_code == 404:
                raise DocFlowSyncError("PREVIEW_NOT_FOUND", f"Preview not found for source {source_id} page {page_number}")
            if not resp.is_success:
                raise DocFlowSyncError("PREVIEW_FETCH_ERROR", f"HTTP {resp.status_code}")
            return resp.content

    async def fetch_and_verify_package(
        self,
        *,
        tenant_id: str,
        package_id: UUID,
        source_record: dict[str, Any] | None = None,
    ) -> VerifiedDocFlowPackage:
        async with self._client() as client:
            m_resp = await client.get(f"/v1/packages/{package_id}")
            if not m_resp.is_success:
                raise DocFlowSyncError("PACKAGE_FETCH_FAILED", f"HTTP {m_resp.status_code}: {m_resp.text}")
            manifest = dict(m_resp.json())

            if manifest.get("schema_version") != EXPECTED_PACKAGE_SCHEMA:
                raise DocFlowSyncError(
                    "UNSUPPORTED_PACKAGE_SCHEMA",
                    f"Expected {EXPECTED_PACKAGE_SCHEMA}, got {manifest.get('schema_version')}",
                )

            source_id = UUID(str(manifest["source_id"]))
            if source_record is None:
                source_record = await self.get_source(source_id)
            if source_record is None:
                raise DocFlowSyncError("SOURCE_DELETED", f"Source {source_id} is no longer accessible.")

            files_map = {str(f["filename"]): f for f in (manifest.get("files") or [])}
            elements_raw: list[dict[str, Any]] = []
            chunks_raw: list[dict[str, Any]] = []

            for fname, out_list in (("elements.jsonl", elements_raw), ("chunks.jsonl", chunks_raw)):
                entry = files_map.get(fname)
                if entry is None:
                    raise DocFlowSyncError("MISSING_PACKAGE_FILE", f"Manifest missing {fname}")
                f_resp = await client.get(str(entry["url"]))
                if not f_resp.is_success:
                    raise DocFlowSyncError("FILE_DOWNLOAD_FAILED", f"Failed downloading {fname}: HTTP {f_resp.status_code}")
                raw = f_resp.content
                if len(raw) != int(entry["size_bytes"]):
                    raise DocFlowSyncError("SIZE_MISMATCH", f"Byte size mismatch for {fname}")
                if hashlib.sha256(raw).hexdigest() != str(entry["sha256"]):
                    raise DocFlowSyncError("SHA256_MISMATCH", f"SHA-256 verification failed for {fname}")
                for line in raw.decode("utf-8").splitlines():
                    if line.strip():
                        out_list.append(json.loads(line))
                if len(out_list) != int(entry["record_count"]):
                    raise DocFlowSyncError("RECORD_COUNT_MISMATCH", f"Record count mismatch for {fname}")

        el_by_id: dict[str, dict[str, Any]] = {str(e["element_id"]): e for e in elements_raw}
        page_count = int(manifest["page_count"])
        printed_labels: dict[int, str | None] = {}
        for e in elements_raw:
            pno = int(e["page_number"])
            if not (1 <= pno <= page_count):
                raise DocFlowSyncError("INVALID_PAGE_NUMBER", f"Element page {pno} outside 1..{page_count}")
            if pno not in printed_labels and e.get("printed_page_label"):
                printed_labels[pno] = str(e["printed_page_label"])

        filename = str(source_record.get("filename") or f"{source_id}.pdf")
        classification = str(source_record.get("classification") or "internal")

        enriched_elements: list[EvidenceElement] = []
        chunk_by_el_id: dict[UUID, dict[str, Any]] = {}
        bboxes_by_chunk: dict[str, list[BoundingBox]] = {}

        for ch in chunks_raw:
            cid = str(ch["chunk_id"])
            linked: list[dict[str, Any]] = []
            bboxes: list[BoundingBox] = []
            for eid_raw in ch.get("element_ids") or []:
                target = el_by_id.get(str(eid_raw))
                if target is None:
                    raise DocFlowSyncError("BROKEN_ELEMENT_LINK", f"Chunk {cid} references unknown element {eid_raw}")
                linked.append(target)
                if target.get("bbox"):
                    bboxes.append(BoundingBox(**target["bbox"]))
            bboxes_by_chunk[cid] = bboxes

            verbatim_text = str(ch["text"])
            enriched_text = enrich_chunk_search_text(
                filename=filename,
                chunk_text=verbatim_text,
                section_path=list(ch.get("section_path") or []),
                linked_elements=linked,
            )
            raw_ids, exact_ids = extract_identifiers(enriched_text)

            first_el = linked[0] if linked else {}
            tc_obj = TableCellData(**first_el["table_cell"]) if first_el.get("table_cell") else None
            el_type = str(first_el.get("element_type") or "paragraph")
            det_uuid = UUID(hashlib.md5(f"{package_id}:{cid}".encode("utf-8")).hexdigest())

            ev_el = EvidenceElement(
                evidence_id=det_uuid,
                tenant_id=tenant_id,
                family_id=source_id,
                revision_id=package_id,
                ingestion_run_id=package_id,
                page_number=int(ch["page_numbers"][0]),
                bbox=bboxes[0] if bboxes else None,
                section_path=list(ch.get("section_path") or []),
                element_type=el_type,  # type: ignore[arg-type]
                raw_text=verbatim_text,
                normalized_text=enriched_text,
                identifiers_raw=raw_ids,
                identifiers_exact=exact_ids,
                table_cell=tc_obj,
                source_hash=sha256_bytes(verbatim_text.encode("utf-8")),
                parser_name=str(manifest.get("parser_name") or "docflow"),
                parser_version=str(manifest.get("parser_version") or "1.0"),
                config_hash=str(manifest["config_hash"]),
                quality_flags=list(ch.get("quality_flags") or []),
            )
            enriched_elements.append(ev_el)
            chunk_by_el_id[det_uuid] = ch

        return VerifiedDocFlowPackage(
            package_id=package_id,
            source_id=source_id,
            filename=filename,
            classification=classification,
            source_sha256=str(manifest["source_sha256"]),
            quality_status=str(manifest["quality_status"]),
            page_count=page_count,
            revision_metadata=manifest.get("revision_metadata"),
            manifest_raw=manifest,
            elements_raw=elements_raw,
            chunks_raw=chunks_raw,
            enriched_elements=enriched_elements,
            chunk_by_element_id=chunk_by_el_id,
            element_bboxes_by_chunk=bboxes_by_chunk,
            printed_label_by_page=printed_labels,
        )
