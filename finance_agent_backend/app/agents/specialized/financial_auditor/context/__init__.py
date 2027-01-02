"""What the Financial Auditor reads before any module runs: the audit window, the Item 8 statements and their line
items, and the footnote tables the judge reads."""

from app.agents.specialized.financial_auditor.context.audit_inputs import (
    BOUGHT_FIELDS,
    AnnualFinancialInput,
    BalanceSheetInput,
    PriorBalanceSheetInput,
    check_audit_window,
    validate_audit_inputs,
)
from app.agents.specialized.financial_auditor.context.bought_companies import add_bought, read_bought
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

__all__ = [
    "AnnualFinancialInput",
    "BOUGHT_FIELDS",
    "BalanceSheetInput",
    "ExtractionResult",
    "PriorBalanceSheetInput",
    "STATEMENT_TYPES",
    "add_bought",
    "build_note_grids",
    "build_statement_grids",
    "check_audit_window",
    "drop_invalid_values",
    "extract_audit_inputs",
    "fetch_debt_note_tables",
    "fetch_footnote_tables",
    "fetch_statement_tables",
    "fetch_supporting_tables",
    "inputs_are_valid",
    "keep_with_gaps",
    "read_bought",
    "resolve_audit_window",
    "validate_audit_inputs",
]
