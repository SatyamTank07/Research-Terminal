"""Saves a filing's tagged facts (ixbrl_facts) as `filing_facts` rows, each linked to the table chunk that prints it.

A table chunk lists the positions of its HTML table(s) in the parsed filing (`table_indices` in its metadata); a fact
carries the position of the table it sits in. A fact outside any table (in the text, or hidden) has no chunk; so does a
fact in a table the chunker did not keep (a page-furniture or heading table).
"""

from typing import Dict, Iterable, List, Optional, Tuple

from app.models import FilingFact
from app.services.ingestion.ixbrl_facts import FilingFacts


def chunk_ids_by_table(chunks: Iterable[Tuple[str, Optional[dict]]]) -> Dict[int, str]:
    """Table position -> chunk id, from (chunk id, chunk metadata) pairs."""
    by_table: Dict[int, str] = {}
    for chunk_id, metadata in chunks:
        for position in (metadata or {}).get("table_indices") or []:
            by_table[position] = chunk_id
    return by_table


def fact_rows(document_id: str, filing: FilingFacts, by_table: Dict[int, str]) -> List[FilingFact]:
    """One row per fact, with its context's period and dimensions and its unit's measure resolved."""
    rows = []
    for fact in filing.facts:
        context = filing.contexts.get(fact.context_id)
        rows.append(FilingFact(
            document_id=document_id,
            chunk_id=None if fact.table_index is None else by_table.get(fact.table_index),
            concept=fact.concept,
            context_id=fact.context_id,
            period_start=context.start if context else None,
            period_end=context.end if context else None,
            dimensions=dict(context.dimensions) if context else {},
            unit=filing.units.get(fact.unit_id, fact.unit_id),
            value=fact.value,
            decimals=fact.decimals,
            scale=fact.scale,
            negated=fact.negated,
            text=fact.text,
            fact_format=fact.fact_format,
            fact_id=fact.fact_id,
            hidden=fact.hidden,
            nil=fact.nil,
            unreadable=fact.unreadable,
            table_index=fact.table_index,
            row_label=fact.row_label,
        ))
    return rows
