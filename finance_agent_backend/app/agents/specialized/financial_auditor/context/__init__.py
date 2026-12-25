"""What the Financial Auditor reads before any module runs: the audit window, the Item 8 statements and their line
items, and the footnote tables the judge reads."""

from app.agents.specialized.financial_auditor.context.audit_inputs import (
    AnnualFinancialInput,
    BalanceSheetInput,
    PriorBalanceSheetInput,
    check_audit_window,
    validate_audit_inputs,
)
from app.agents.specialized.financial_auditor.context.extract import (
    ExtractionResult,
    build_note_grids,
    build_statement_grids,
    extract_audit_inputs,
)
from app.agents.specialized.financial_auditor.context.fetch import (
    STATEMENT_TYPES,
    fetch_debt_note_tables,
    fetch_footnote_tables,
    fetch_statement_tables,
    fetch_supporting_tables,
    resolve_audit_window,
)
from app.agents.specialized.financial_auditor.context.gaps import (
    drop_invalid_values,
    inputs_are_valid,
    keep_with_gaps,
)
from app.agents.specialized.financial_auditor.context.transcribe import (
    canonical_inputs,
    gap_fill_transcribed_inputs,
    render_transcription_prompt,
)

__all__ = [
    "AnnualFinancialInput",
    "BalanceSheetInput",
    "ExtractionResult",
    "PriorBalanceSheetInput",
    "STATEMENT_TYPES",
    "build_note_grids",
    "build_statement_grids",
    "canonical_inputs",
    "check_audit_window",
    "drop_invalid_values",
    "extract_audit_inputs",
    "fetch_debt_note_tables",
    "fetch_footnote_tables",
    "fetch_statement_tables",
    "fetch_supporting_tables",
    "gap_fill_transcribed_inputs",
    "inputs_are_valid",
    "keep_with_gaps",
    "render_transcription_prompt",
    "resolve_audit_window",
    "validate_audit_inputs",
]
