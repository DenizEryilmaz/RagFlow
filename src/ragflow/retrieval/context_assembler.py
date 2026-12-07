"""Parent context enrichment, deduplication, and token-budget assembly for retrieved evidence."""
from __future__ import annotations

import math
from uuid import UUID

from ragflow.domain.models import EvidenceAnchor


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate (~3.5 chars/token for TR/EN technical text + identifiers)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.5))


class EvidenceContextAssembler:
    """Deduplicates whole-table vs cell overlaps and enforces strict token budgets."""

    def __init__(self, *, max_context_tokens: int = 1200):
        if max_context_tokens < 64:
            raise ValueError("max_context_tokens en az 64 olmalıdır.")
        self.max_context_tokens = max_context_tokens

    def assemble(
        self,
        anchors: list[EvidenceAnchor],
        *,
        eligible_revision_ids: set[UUID],
    ) -> tuple[list[EvidenceAnchor], int]:
        """Filter, deduplicate, and bound anchors within `max_context_tokens`.

        Hard invariant: raises AssertionError if any anchor belongs to a non-eligible revision.
        """
        for anc in anchors:
            if anc.revision_id not in eligible_revision_ids:
                raise ValueError(
                    f"Eligibility invariant violation: revision {anc.revision_id} is not in eligible pool."
                )

        # Track (revision_id, page_number, table_id) already covered by fine-grained `table_cell` anchors
        covered_tables: set[tuple[UUID, int]] = {
            (a.revision_id, a.page_number)
            for a in anchors
            if a.element_type == "table_cell"
        }

        selected: list[EvidenceAnchor] = []
        seen_ids: set[UUID] = set()
        used_tokens = 0

        for anc in anchors:
            if anc.evidence_id in seen_ids:
                continue
            # Suppress redundant whole-table dump when a specific cell on the same revision/page is already ranked
            if anc.element_type == "table" and (anc.revision_id, anc.page_number) in covered_tables:
                continue

            header_prefix = " > ".join(anc.section_path)
            rendered = f"[{anc.revision_label} p.{anc.page_number} | {header_prefix}] {anc.raw_text}"
            tok_cost = estimate_tokens(rendered)

            if selected and (used_tokens + tok_cost > self.max_context_tokens):
                continue

            seen_ids.add(anc.evidence_id)
            selected.append(anc)
            used_tokens += tok_cost

        return selected, used_tokens
