"""What the integrity review records: identity checks, completeness, usability, data quality and input corrections."""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from app.agents.specialized.financial_auditor.context.extract import REQUIRED_ANNUAL_FIELDS, REQUIRED_BALANCE_FIELDS
from app.agents.specialized.financial_auditor.context.gaps import NOT_REPORTED, gap_status

# Every audit is "deterministic" now; "llm_fallback" (a model supplied the inputs) keeps older saved audits readable.
ExtractionMode = Literal["deterministic", "llm_fallback"]


@dataclass(frozen=True)
class StatementIntegrity:
    """Whether the parsed statements can carry a deterministic audit."""

    identity_checks: List[Dict[str, Any]]
    completeness_score: float
    is_usable: bool

    @property
    def failed_identity_checks(self) -> List[Dict[str, Any]]:
        return [c for c in self.identity_checks if c.get("status") == "failed"]


class AuditDataQuality(BaseModel):
    """Provenance and integrity diagnostics for the numbers in the audit."""

    extraction_mode: ExtractionMode = Field(
        "deterministic", description="deterministic = Python-parsed statements; llm_fallback = an older audit whose "
                                     "inputs a model transcribed"
    )
    extractor: Optional[Literal["tagged", "names"]] = Field(
        None, description="tagged = read from the filing's iXBRL facts; names = matched by printed row names"
    )
    completeness_score: Optional[float] = Field(
        None, description="Share of institutionally expected latest-year line items that were found (0-1)"
    )
    missing_fields: List[str] = Field(default_factory=list)
    identity_checks: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Accounting identity checks run: what each covers, both sides, and the fields a failed one removed",
    )
    cross_filing_differences: List[Dict[str, Any]] = Field(
        default_factory=list, description="Same field/year reported differently by consecutive filings"
    )
    reconciliation_log: List[str] = Field(
        default_factory=list, description="Every correction, gap-fill or override applied to extracted inputs"
    )
    field_provenance: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict, description="FY<year>.<field> -> source statement, row labels, chunk_id"
    )
    warnings: List[str] = Field(default_factory=list)

    def derived_notes(self, field: str) -> List[str]:
        """'FY<year>: how it was computed' for each year whose value of `field` was derived, not printed."""
        notes = []
        for key, entry in sorted(self.field_provenance.items()):
            if key.endswith(f".{field}") and entry.get("derived"):
                notes.append(f"{key.split('.', 1)[0]}: {entry['derived']}")
        return notes

    def required_gaps(self) -> List[Tuple[int, str, str]]:
        """(fiscal year, line, why) of each line an audit normally has and this one could not read. A line the filing
        does not print is no gap."""
        if self.extraction_mode != "deterministic":  # an older saved audit
            return []
        gaps = []
        for entry in self.missing_fields:
            year, _, line = entry.partition(".")
            field = line.removeprefix("balance_sheet.").split(" ")[0]
            if field not in (*REQUIRED_ANNUAL_FIELDS, *REQUIRED_BALANCE_FIELDS, "share_count"):
                continue
            status = gap_status(self.field_provenance, int(year.removeprefix("FY")), field)
            if status != NOT_REPORTED:
                gaps.append((int(year.removeprefix("FY")), field, status))
        return gaps


class InputCorrection(BaseModel):
    """A cited override of one deterministically extracted line item."""

    target: Literal["annual", "balance_sheet", "prior_balance_sheet"]
    fiscal_year: int
    field: str
    value: float
    reason: str
    source_chunk_id: Optional[str] = None
