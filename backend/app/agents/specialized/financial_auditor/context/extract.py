"""Deterministic 10-K Statement Line-Item Extraction.

Maps parsed Item 8 statement tables (income statement, balance sheet, cash flows)
onto the canonical inputs of `build_audit`, so the Financial Auditor's
numbers come from Python rather than LLM transcription.

Design rules:
- Generic US-GAAP label synonyms only; no company-specific line items.
- Latest Filing Precedence: grids are supplied newest filing first, and the first
  filing that reports a value for a (field, year) wins. Divergent values reported
  by older filings are surfaced as `cross_filing_differences` (restatement candidates).
- Values are never silently "fixed": accounting identities are checked by the
  statement_integrity module.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.services.financial_tables import (
    StatementGrid,
    StatementRow,
    normalize_label,
    parse_statement_table,
    parse_value_token,
    render_clean_statement,
)

logger = logging.getLogger("finance_agent.agents.financial_auditor")

# The most shares any US filer prints, in millions (the largest count is about 25 billion): a reading of a share count
# above it is in the wrong unit.
MAX_SHARE_COUNT_MILLIONS = 30_000.0
# A printed share count divided by these gives millions: a count in millions, in thousands, in single shares.
SHARE_UNIT_DIVISORS = (1.0, 1000.0, 1_000_000.0)
# A count read in another unit to agree with the year's other count must still be a million shares or more: below
# that, a small figure (a per-share amount) would pass for a count a thousand times smaller.
MIN_MOVED_SHARE_COUNT_MILLIONS = 1.0
CROSS_FILING_TOLERANCE_PCT = 0.5
# How close pretax -/+ tax must come to net income for the tax line's sign to be read from it.
TAX_SIGN_TIE_PCT = 2.0

REQUIRED_ANNUAL_FIELDS = [
    "revenue",
    "operating_income",
    "net_income",
    "operating_cash_flow",
    "capital_expenditures",
]
# Latest-year income lines the audit expects; a missing one is listed in missing_fields but does not shrink the window.
LATEST_YEAR_FIELDS = ["gross_profit", "pretax_income", "income_tax_expense", "depreciation_amortization",
                      "stock_based_compensation"]


def window_fields(operating_income_printed: bool = True) -> List[str]:
    """The annual fields every audited year needs. Operating income drops out only when the filing is known not to
    print the line (the tagged extraction's "not reported"); a line that could not be read is still required, so
    that year leaves the window and the audit takes its usual fallback."""
    if operating_income_printed:
        return list(REQUIRED_ANNUAL_FIELDS)
    return [f for f in REQUIRED_ANNUAL_FIELDS if f != "operating_income"]
DEBT_FIELDS = ["short_term_debt", "long_term_debt"]
# Lines the row names add up over every matching row. No row at all is a name they do not know, or no such line.
SUMMED_FIELDS = [*DEBT_FIELDS, "marketable_securities"]
NO_ROW = "gap: no row found"
REQUIRED_BALANCE_FIELDS = ["cash_and_equivalents", "stockholders_equity"]
SHARE_COUNT_FIELDS = ["weighted_diluted_shares", "period_end_shares_outstanding"]


# ==============================================================================
# 1. Generic US-GAAP Label Synonyms (ordered: earlier patterns win)
# ==============================================================================
INCOME_STATEMENT_SYNONYMS: Dict[str, List[str]] = {
    # The sales / revenue caption (S-X 5-03 caption 1). A total that adds other income (equity affiliates, interest,
    # gains: captions 7 and 12) is the top line only when the filer prints nothing else.
    "revenue": [
        r"^total (net )?(operating )?revenues?$",
        r"^total (net )?sales( and (other )?(operating )?revenues?)?$",
        r"^total (net )?revenues? and (net )?sales$",
        r"^(net )?sales$",
        r"^(net )?(operating )?revenues?$",
        r"^sales and other operating revenues?$",
        r"^sales to customers$",
        r"^total revenues? and other income$",
    ],
    "cost_of_revenue": [
        r"^total cost of (revenues?|sales|goods sold)$",
        r"^total costs? of (revenues?|sales)$",
        r"^cost of (revenues?|sales|goods sold)( \(.*\))?$",
    ],
    "gross_profit": [r"^(total )?gross (profit|margin)$"],
    "operating_expenses": [r"^total operating expenses$"],
    "operating_income": [
        r"^(total )?operating income( \(loss\))?$",
        r"^(income|loss)( \(loss\))? from operations$",
        r"^operating (profit|loss|income \(loss\))$",
        r"^operating earnings( \(loss\))?$",
        r"^(earnings|profit)( \(loss\))? from operations$",
    ],
    "interest_income": [r"^interest income(, net)?$", r"^interest and dividend income$"],
    # Gross interest cost only: "interest expense, net" / "interest and other income" are rejected.
    # Gross interest cost; interest capitalized into assets was never expensed, so "net of portion capitalized" is
    # still gross. "Interest expense, net" (of interest income) is not.
    "interest_expense": [
        r"^interest expense$",
        r"^interest expense on (debt|borrowings)$",
        r"^interest and debt expense$",
        r"^interest expense, net of (the )?(portion|amounts?|interest) capitalized$",
    ],
    "pretax_income": [
        r"^(consolidated )?(income|earnings|profit|loss)( \(loss\))?.* before .*tax",
        r"^(total )?pre-?tax (income|earnings|profit)( \(loss\))?$",
    ],
    "income_tax_expense": [
        r"^(?!.*\bbefore\b)(?!.*net of tax)(?=.*\b(provision|benefit|expense)\b).*\bincome tax",
        r"^(provision for )?income taxes$",
        r"^(?!.*\bbefore\b)(?!.*\bother than\b)(provision|benefit|\(?provision\)?/\(?benefit\)?).* taxes on income$",
        r"^(income )?tax expense( \(benefit\))?$",
    ],
    # Net income of the whole group, the noncontrolling share included.
    "net_income_total": [
        r"^(consolidated )?net (income|earnings|loss)( \(loss\))?$",
        r"^net (income|earnings)( \(loss\))? before allocation to non-?controlling interests?$",
        r"^(net )?(profit|income|earnings) of consolidated and affiliated compan(y|ies)$",
    ],
    # The owners' line: never one allocated to other holders (participating securities, preferred stock, unvested
    # awards) or to discontinued operations.
    "net_income_attributable": [
        r"^(?!.*\b(participating|preferred|allocated|unvested|restricted|discontinued)\b)"
        r"(consolidated )?(net )?(income|earnings|profit)( \(loss\))? \(?attributable to (?!non|redeemable)",
    ],
}

# A heading that is the sales / revenues caption itself ("Revenues", "Net sales and revenues"), and any line naming
# a cost or an expense: a bare "Total" under the first, above the second, closes the top-line block.
TOP_LINE_HEADING = re.compile(r"^(net )?(operating )?(sales|revenues?)( and (other )?(operating )?(sales|revenues?))?$")
COST_LINE = re.compile(r"\b(costs?|expenses?)\b")
# A cost or expense line that can print either sign ("Other income (expense), net", "Restructuring credits"): it does
# not show the statement's sign convention.
EITHER_SIGN_LINE = re.compile(r"\b(income|benefits?|gains?|credits?|recover(y|ies)|reversals?|net)\b")
# The noncontrolling share of net income, printed between the group total and the owners' line.
NONCONTROLLING_INCOME_ROW = r"^(?!.*\b(including|before)\b).*non-?controlling interests?"
# Net income attributable to the owners equals the group total less the noncontrolling share. Without a
# noncontrolling line to tie it to, it must stay within half of the total either way: a noncontrolling share is
# rarely above half of a group's earnings, while a line allocated to other holders (participating securities,
# preferred dividends) is a few percent of it.
ATTRIBUTABLE_TO_TOTAL = (0.5, 1.5)
# Three printed figures (total, noncontrolling, owners) each rounded to the $ million.
NONCONTROLLING_TIE_OUT_TOLERANCE = 1.5

CASH_FLOW_SYNONYMS: Dict[str, List[str]] = {
    "net_income_cf": [r"^net (income|earnings|loss)( \(loss\))?( including .*)?$"],
    "depreciation_amortization": [r"depreciation"],
    "stock_based_compensation": [
        r"(stock|share)[- ]based compensation",
        r"^(stock|share)[- ]?(based )?(compensation|payments?)( expense)?$",
    ],
    "deferred_income_taxes": [r"^deferred (income )?tax"],
    "operating_cash_flow": [
        r"cash.*(provided|generated|from|used).*operating activities",
        r"^(?!.*discontinued)net cash\b.*\b(from|by|in|for) operations$",
        r"^total operating activities$",
    ],
    "capital_expenditures": [
        r"^capital expenditures",
        r"^(purchases?|payments? for( the)?( acquisition of)?|additions? to|acquisitions? of|expenditures? for)\b"
        r".*(property|plant|equipment|fixed assets)",
    ],
}

# Amortization of intangible assets printed on its own row (not of debt costs, premiums or leases).
AMORTIZATION_ROW = r"^amortization( of (acquired |purchased )?intangibles?( assets)?)?$"
BALANCE_SHEET_SYNONYMS: Dict[str, List[str]] = {
    "cash_and_equivalents": [r"^cash and cash equivalents$", r"^cash and equivalents$", r"^cash$"],
    "accounts_receivable": [
        r"^accounts receivable",
        r"^(trade )?receivables?(, net)?$",
        r"^trade (accounts )?receivables?",
        r"^receivables?\s*[-–—]+\s*trade\b",
    ],
    # A total under its component lines (raw materials, finished goods) first, so a component is never the total.
    "inventories": [r"^total inventor(y|ies)$", r"^(merchandise )?inventor(y|ies)"],
    # A bare "Current assets" row carries values only as the subtotal (as a heading it has none).
    "current_assets": [r"^total current assets$", r"^current assets$"],
    "total_assets": [r"^total assets$"],
    "accounts_payable": [r"^accounts payable", r"^trade (accounts )?payables?(, net)?$"],
    "current_liabilities": [r"^total current liabilities$", r"^current liabilities$"],
    "total_liabilities": [r"^total liabilities$"],
    # The owners' equity: a line naming the company or its owners wins over the group total, which also holds the
    # noncontrolling interests; the generic total is the owners' equity only when the filer prints no such line.
    "stockholders_equity": [
        r"^total (?!.*liabilit)(?!(stockholders|shareholders|shareowners)\b).+ (stockholders|shareholders|shareowners)'?s?'? "
        r"(equity|deficit|investment)$",
        r"^(total )?(stockholders|shareholders|shareowners)'?s?'? equity attributable to (?!non)",
        r"^(total )?equity attributable to (the )?(stockholders|shareholders|shareowners|owners)\b",
        r"^(?!.*non-?controlling)(?!.*liabilit).+ share of (total )?equity$",
        r"^total (stockholders|shareholders|shareowners)'?s?'? (equity|deficit|investment)",
        r"^total (?!.*liabilit).*(stockholders|shareholders|shareowners)'?s?'? equity$",
        r"^total equity$",
    ],
    "noncontrolling_interests": [
        r"^(total )?(non-?redeemable )?non-?controlling interests?( in (consolidated )?subsidiaries)?( \(.*\))?$",
        r"^(total )?equity attributable to non-?controlling interests?$",
    ],
    "redeemable_noncontrolling_interests": [r"^redeemable non-?controlling"],
    "total_liabilities_and_equity": [r"^total liabilities(,)? .*and .*equity"],
}

SECURITIES_PATTERNS = [
    r"^short-term (investments|marketable securities)",
    r"^(current |non-?current )?marketable securities$",
    r"^investments in marketable securities",
    r"^available-for-sale (debt )?securities",
]
DEBT_ROW_PATTERN = re.compile(
    r"\b(debt|borrowings|commercial paper|notes payable|(notes and )?loans payable|term loans?|senior notes"
    r"|convertible .*notes)\b"
)
DEBT_ROW_EXCLUDE = re.compile(r"^total|deferred|issuance|interest payable|accrued")
# Debt note rows: the current portion moved out of long-term debt, and the long-term remainder the balance sheet shows.
NOTE_CURRENT_DEBT_ROW = r"current (portion|maturities) of long[- ]term debt$"
NOTE_LONG_TERM_DEBT_ROW = r"^long[- ]term debt(, net)?( of current (portion|maturities))?$"
# The note's long-term debt must equal the balance sheet's to the printed $ million.
DEBT_NOTE_TIE_OUT_TOLERANCE = 0.5
# Debt lines that merge finance leases ("Debt and finance leases, net of current portion"), and the debt table rows
# that split them: debt alone, and debt with finance leases (which must tie out to the balance-sheet lines).
FINANCE_LEASE_LABEL = re.compile(r"finance lease")
NOTE_TOTAL_DEBT_ROW = r"^total debt$"
NOTE_DEBT_WITH_FINANCE_LEASES_ROW = r"^total debt and finance leases?$"
# Period-end shares in the common stock caption, in the ways filers word it, tried in this order:
# "3,751 and 3,216 shares issued and outstanding" (one count per column, in column order),
# "Outstanding shares — 503 and 509" (the same, numbers after the words),
# "24,304 shares issued and outstanding as of January 25, 2026; 24,477 shares ... as of January 26, 2025"
# (each count followed by its own date; matched to the column by the date's year).
SHARES_OUTSTANDING_CAPTION = re.compile(
    r"([\d,]+(?:\.\d+)?) and ([\d,]+(?:\.\d+)?) shares (?:were )?(?:issued and )?outstanding"
)
SHARES_OUTSTANDING_AFTER_LABEL = re.compile(r"outstanding shares\s*[—–-]\s*([\d,]+(?:\.\d+)?) and ([\d,]+(?:\.\d+)?)")
SHARES_OUTSTANDING_AS_OF = re.compile(
    r"([\d,]+(?:\.\d+)?) shares (?:were )?(?:issued and )?outstanding as of [a-z]+ \d{1,2}, ((?:19|20)\d{2})"
)
# A caption about shares that are not common shares outstanding.
NOT_COMMON_SHARES_CAPTION = re.compile(r"\b(preferred|preference|treasury)\b")
# A caption counting one class of common stock ("Class A convertible — 281 and 290 shares outstanding").
SHARE_CLASS_CAPTION = re.compile(r"\bclass [a-z0-9]\b")
# A row naming diluted together with an average / weighted share count, or the shares used to compute diluted EPS;
# an earnings-per-share row ("Diluted net income per share") names neither.
DILUTED_SHARE_ROW = re.compile(
    r"weighted.average.*diluted|diluted.*weighted|^diluted .*shares|(average|weighted).*shares.*diluted"
    r"|^shares used .*diluted|fully diluted .*\b(shares|units)\b"
)
# A per-share amount ("Earnings per share - fully diluted", "Diluted net income per share - Class A shares"): EPS
# wording without the denominator's own words ("shares used to compute ...", "weighted average ...").
PER_SHARE_AMOUNT = re.compile(r"per (common )?(share|unit)|\beps\b|earnings per")
SHARE_DENOMINATOR = re.compile(r"weighted|average|shares used|used (in|to)|number of")
# Period-end shares in a supporting note: the closing row of a share roll-forward (a table about shares that also
# opens with a beginning balance), or a "shares outstanding as of / at" line.
SHARE_ROLL_END = re.compile(r"^balances?,? (at |as of )?(the )?end of (the )?(period|year)$")
SHARE_ROLL_START = re.compile(r"^balances?,? (at |as of )?(the )?beginning of")
SHARES_OUTSTANDING_AT = re.compile(r"^(common )?shares (of common stock )?outstanding,? (as of|at)\b")
# The period-end count and the year's diluted weighted count sit near each other (buybacks or issuance move them by a
# few percent a year): a period-end count from a note is accepted only near the diluted count, and a diluted count
# far from the period-end count is dropped (an EPS figure or a dollar roll-forward read as shares lands far away).
PERIOD_END_TO_DILUTED = (0.7, 1.3)
# A share count's unit as stated for shares ("shares in thousands", "thousands of shares", a shares column headed
# "(in thousands)"), and a table unit that excepts share counts ("in thousands, except share data"; "except per share"
# excepts only the per-share amounts).
SHARES_UNIT = re.compile(r"\bshares?\b[^.;]*?\bin (thousands|millions)\b|\b(thousands|millions) of shares\b")
ROW_UNIT = re.compile(r"\bin (thousands|millions)\b|\((thousands|millions)\)")
EXCEPT_SHARES = re.compile(r"\bexcept\b[^.;)]*?(?<!per )(?<!per-)\bshares?\b")
# An equity statement printed with a balance row per date ("Balance January 30, 2031", "Balances as of May 31, 2031")
# and a column per equity component: the share count sits in the column headed shares (common, not preferred or
# treasury) or "Outstanding" in a table about shares; a flow (stock compensation) sits between two balance rows.
BALANCE_DATE_ROW = re.compile(
    r"^balances?,?\s+(?:at\s+|as of\s+)?(?P<month>[a-z]+)\.?\s+(?P<day>\d{1,2}),?\s+(?P<year>(?:19|20)\d{2})$"
)
NOT_COMMON_SHARES_HEAD = re.compile(r"preferred|treasury|amount|\$|value")
# Treasury stock columns, and the one of them holding its share count (not its cost).
TREASURY_HEAD = re.compile(r"\btreasury\b")
TREASURY_SHARES_HEAD = re.compile(r"^(?!.*(amount|\$|value|cost)).*\bshares\b")
# An EPS note: it prints earnings per share and no revenue line. Its diluted count is a row naming diluted shares,
# else the last share-count row under a diluted heading (the total after the dilutive securities are added).
EPS_ROW = re.compile(r"per (common )?share|\beps\b|earnings per|assuming (full )?dilution")
SHARE_COUNT_ROW = re.compile(r"(weighted|average).*shares|shares used|equivalent shares")
NOT_A_SHARE_COUNT = re.compile(r"anti-?dilut|excluded")
# Lines read from a note when the statements print none: the note's own total line, anchored so a tax-effect or
# after-tax line is never it. Interest is gross cost, as on the income statement.
# A payables line that also holds accrued liabilities (wages, taxes, interest), which move differently from what
# suppliers are owed; the note that breaks it down (it prints the same total) gives the trade payables line.
COMBINED_PAYABLES = re.compile(r"payables? and (accrued|other)|accrued .*and .*payables?")
TRADE_PAYABLES_ROW = re.compile(r"^(trade )?(accounts )?payables?(\s*[-–—]\s*trade)?(, trade)?(, net)?$")
NOTE_LINE_PATTERNS: Dict[str, List[str]] = {
    # The expense line: a "Stock-based compensation" line without it can be the paid-in capital credit, which
    # differs from the charge (capitalized or liability-classified awards).
    "stock_based_compensation": [r"^(total )?(stock|share)[- ]?(based )?(compensation|payments?) (expense|cost)$"],
    "interest_expense": INCOME_STATEMENT_SYNONYMS["interest_expense"],
}
# A unit word in a note's title, intro or column heads: the note states its own unit.
NOTE_UNIT_WORDS = re.compile(r"\b(thousands|millions|billions)\b")
# Gross interest in a year is below half of total assets even for a company whose debt is three times its assets at a
# 15% coupon (45%); a note read a thousand times too large lands far above it.
NOTE_INTEREST_TO_TOTAL_ASSETS = 0.5
DILUTED_SHARE_SECTION = re.compile(r"weighted|shares used|number of shares|shares outstanding|denominator")
DILUTED_SHARE_LABEL = re.compile(r"^diluted( shares)?$|weighted.average.*diluted|diluted.*weighted|^diluted .*shares")


# ==============================================================================
# 2. Extraction Result Container
# ==============================================================================
@dataclass
class ExtractionResult:
    """Deterministically extracted audit inputs with provenance, missing fields and cross-filing differences."""

    fiscal_year: int
    extractor: str = "names"  # "tagged" when read from the filing's iXBRL facts (context/tagged)
    years: List[int] = field(default_factory=list)
    annual: Dict[int, Dict[str, float]] = field(default_factory=dict)
    balance: Dict[int, Dict[str, float]] = field(default_factory=dict)
    field_provenance: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    missing_fields: List[str] = field(default_factory=list)
    cross_filing_differences: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    clean_tables: Dict[str, str] = field(default_factory=dict)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    # The identities the tagged extraction ran (tagged/audit_checks.py); None: statement_integrity runs its own.
    identity_checks: Optional[List[Dict[str, Any]]] = None
    has_gaps: bool = False  # kept although a required line is missing (context/gaps.py)

    # ------------------------------------------------------------------
    def to_annual_inputs(self) -> List[Dict[str, Any]]:
        """Builds `AnnualFinancialInput`-compatible dicts for the contiguous audit window."""
        return self._annual_records(self.years)

    def _annual_records(self, years: List[int]) -> List[Dict[str, Any]]:
        out = []
        for yr in years:
            vals = dict(self.annual.get(yr, {}))
            bs = self.balance.get(yr, {})
            record: Dict[str, Any] = {"fiscal_year": yr}
            for key in [
                "revenue", "gross_profit", "cost_of_revenue", "operating_expenses", "operating_income",
                "interest_income", "interest_expense", "pretax_income", "income_tax_expense", "net_income",
                "net_income_total",
                "operating_cash_flow", "capital_expenditures", "depreciation_amortization",
                "stock_based_compensation", "deferred_income_taxes", "diluted_weighted_shares",
            ]:
                if vals.get(key) is not None:
                    record[key] = vals[key]
            for key in ["accounts_receivable", "inventories", "accounts_payable", "total_assets"]:
                if bs.get(key) is not None:
                    record[key] = bs[key]
            if bs.get("period_end_shares_outstanding") is not None:
                record["period_end_shares_outstanding"] = bs["period_end_shares_outstanding"]
            out.append(record)
        return out

    def to_balance_sheet_input(self) -> Dict[str, Any]:
        bs = self.balance.get(self.fiscal_year, {})
        keys = [
            "cash_and_equivalents", "marketable_securities", "short_term_debt", "long_term_debt",
            "stockholders_equity", "weighted_diluted_shares", "period_end_shares_outstanding",
            "current_assets", "current_liabilities", "total_assets", "noncontrolling_interests",
        ]
        record: Dict[str, Any] = {"fiscal_year": self.fiscal_year}
        for k in keys:
            if bs.get(k) is not None:
                record[k] = bs[k]
        self._mark_securities_apart(record, self.fiscal_year)
        if bs.get("noncontrolling_interests") is None and self._is_gap(self.fiscal_year, "noncontrolling_interests"):
            record["unread_noncontrolling_interests"] = True
        return self._mark_unreadable_debt(record, self.fiscal_year)

    def to_prior_balance_sheet_input(self) -> Optional[Dict[str, Any]]:
        prior_year = self.fiscal_year - 1
        bs = self.balance.get(prior_year)
        if not bs or bs.get("cash_and_equivalents") is None or bs.get("stockholders_equity") is None:
            return None
        record: Dict[str, Any] = {"fiscal_year": prior_year}
        for k in [
            "cash_and_equivalents", "marketable_securities", "short_term_debt", "long_term_debt",
            "stockholders_equity", "total_assets",
        ]:
            if bs.get(k) is not None:
                record[k] = bs[k]
        self._mark_securities_apart(record, prior_year)
        return self._mark_unreadable_debt(record, prior_year)

    def _is_gap(self, year: int, name: str) -> bool:
        """The extraction says the line could not be read. The names extractor says so of its summed lines only
        (`SUMMED_FIELDS`); any other line it does not find leaves no record."""
        return str(self.field_provenance.get(f"FY{year}.{name}", {}).get("status") or "").startswith("gap")

    def _mark_securities_apart(self, record: Dict[str, Any], year: int) -> None:
        """Securities that could not be read whole: the clear lines count, every other amount is named."""
        if "marketable_securities" in record or not self._is_gap(year, "marketable_securities"):
            return
        entry = self.field_provenance[f"FY{year}.marketable_securities"]
        record["marketable_securities"] = entry.get("counted") or 0.0
        record["uncounted_securities"] = entry.get("not_counted") or [{"label": "any marketable securities (they could not be read)"}]

    def unreadable_debt(self, year: int) -> List[str]:
        """Debt lines of `year` that could not be read (a gap, not "none reported")."""
        return [k for k in DEBT_FIELDS if self.balance.get(year, {}).get(k) is None and self._is_gap(year, k)]

    def _mark_unreadable_debt(self, record: Dict[str, Any], year: int) -> Dict[str, Any]:
        unread = self.unreadable_debt(year)
        for k in unread:
            record[k] = None  # unknown, not 0
        total = self.balance.get(year, {}).get("total_debt")
        if unread and total is not None:  # only the split is unknown: the debt lines were read together
            record["total_debt"] = total
        return record

    def settle_missing_rows(self, tagged: Optional["ExtractionResult"]) -> None:
        """Decides each debt or securities line the row names did not find: none reported (0) when the filing's own tags say there is
        none, else a named gap. The tags only confirm a zero here, an amount is never taken over from them."""
        for key, entry in self.field_provenance.items():
            year, _, name = key.removeprefix("FY").partition(".")
            if entry.get("status") != NO_ROW:
                continue
            if tagged is not None and tagged.reports_none(int(year), name):
                self.balance[int(year)][name] = 0.0
                entry.update(status="not reported", reason="no row found, and the filing's tags report none")
            elif int(year) == self.fiscal_year:
                self.missing_fields.append(f"FY{year}.balance_sheet.{name}")
                effect = ("total and net debt are unknown, not counted as $0" if name in DEBT_FIELDS
                          else "liquid cash and net debt leave out any there are")
                self.warnings.append(f"FY{year}: no {name.replace('_', '-')} row was found and no tag confirms that there is "
                                     f"none; {effect}.")

    def reports_none(self, year: int, name: str) -> bool:
        """The line was read as zero, or the filing does not report it."""
        status = self.field_provenance.get(f"FY{year}.{name}", {}).get("status")
        return status == "not reported" or (status == "picked" and self.balance.get(year, {}).get(name) == 0)

    def to_tool_kwargs(self) -> Dict[str, Any]:
        """Keyword arguments for `build_audit_from_inputs` (validated into Pydantic models by the caller)."""
        return {
            "annual_financials": self.to_annual_inputs(),
            "balance_sheet": self.to_balance_sheet_input(),
            "prior_balance_sheet": self.to_prior_balance_sheet_input(),
        }


# ==============================================================================
# 3. Row Matching Helpers
# ==============================================================================
def _find_row(
    grid: StatementGrid,
    patterns: List[str],
    year: Optional[int] = None,
    start: Optional[int] = None,
    end: Optional[int] = None,
) -> Optional[StatementRow]:
    """First value row (pattern order, then statement order) whose label matches and has a value for `year`."""
    for pat in patterns:
        rx = re.compile(pat)
        for row in grid.value_rows:
            if start is not None and row.index <= start:
                continue
            if end is not None and row.index >= end:
                continue
            if not rx.search(row.norm_label):
                continue
            if year is not None and year not in row.values:
                continue
            return row
    return None


def _scaled(grid: StatementGrid, value: float) -> float:
    return round(value / grid.scale_divisor, 4) if grid.scale_divisor else value


def _share_unit(grid: StatementGrid, label: str = "", head: str = "") -> Tuple[str, Optional[float]]:
    """How a share count's unit is known, with its divisor to millions: "stated" for shares (the row, the column, or
    the title, the sentence above the table and the label column's head: "shares in thousands"), "except" (the table
    states a unit and excepts share counts from it: "in thousands, except share data"), "statement" (the table's own
    unit holds for its share counts), or "size" (nothing stated)."""
    # Other columns' heads are not read for the table: "Amount (in thousands)" names a dollar column.
    table = " ".join([grid.title or "", grid.intro, grid.column_heads[0] if grid.column_heads else ""]).lower()
    match = next((m for m in (ROW_UNIT.search(label.lower()), ROW_UNIT.search(head.lower()), SHARES_UNIT.search(table))
                  if m), None)
    if match:
        return "stated", {"thousands": 1000.0, "millions": 1.0}[next(g for g in match.groups() if g)]
    if EXCEPT_SHARES.search(table):
        return "except", grid.scale_divisor
    if grid.scale_divisor != 1.0 or re.search(r"\bin millions\b", table):
        return "statement", grid.scale_divisor
    return "size", None


def _share_readings(grid: StatementGrid, value: float, label: str = "", head: str = "") -> List[float]:
    """The readings of a printed share count in millions, the likeliest first; none above `MAX_SHARE_COUNT_MILLIONS`.

    A unit stated for shares is the only reading (`_share_unit`). Otherwise the statement's own unit comes first, or
    is left out when the statement excepts share counts, then each other unit, largest first: a count that fits in
    millions is read in millions, else in thousands, else in single shares.
    """
    basis, divisor = _share_unit(grid, label, head)
    plausible = [d for d in SHARE_UNIT_DIVISORS if abs(value) / d <= MAX_SHARE_COUNT_MILLIONS]
    if basis == "stated" and divisor in plausible:
        plausible = [divisor]
    elif basis == "except":
        plausible = [d for d in plausible if d != divisor]
    elif basis == "statement" and divisor in plausible:
        plausible = [divisor] + [d for d in plausible if d != divisor]
    return [round(value / d, 6) for d in plausible]


def _table_shares(grid: StatementGrid, value: float, label: str = "", head: str = "") -> Optional[float]:
    """A share count read from a table, in millions (`_share_readings`), or None when no unit makes it a count."""
    readings = _share_readings(grid, value, label, head)
    return readings[0] if readings else None


def _is_per_share_amount(row: StatementRow) -> bool:
    """A row of per-share amounts: EPS wording without the denominator's, or a "$" in its cells."""
    label = row.norm_label
    return bool(PER_SHARE_AMOUNT.search(label) and not SHARE_DENOMINATOR.search(label)) or any(
        "$" in c for c in row.cells[1:])


def _find_diluted_shares_row(grid: StatementGrid, year: int) -> Optional[StatementRow]:
    for row in grid.value_rows:
        if year not in row.values or _is_per_share_amount(row):
            continue
        label = row.norm_label
        if DILUTED_SHARE_ROW.search(label):
            return row
        # A bare "Diluted" sub-row under a share-count heading ("- Diluted 2": a list dash and a footnote digit).
        bare = re.sub(r"^[-–—\s]+|\s+\d$", "", label)
        if re.fullmatch(r"diluted( shares)?", bare) and row.section and DILUTED_SHARE_SECTION.search(row.section):
            return row
    return None


def _attributable_ties_out(grid: StatementGrid, year: int, attributable: float, total: float) -> bool:
    """Whether the owners' net income is the group total less the noncontrolling share the statement prints, or,
    without one that ties, within `ATTRIBUTABLE_TO_TOTAL` of the total."""
    nci = _find_row(grid, [NONCONTROLLING_INCOME_ROW], year)
    if nci is not None:
        noncontrolling = abs(_scaled(grid, nci.values[year]))
        if abs(abs(total - attributable) - noncontrolling) <= NONCONTROLLING_TIE_OUT_TOLERANCE:
            return True
    low, high = ATTRIBUTABLE_TO_TOTAL
    return total != 0 and low <= attributable / total <= high


def _costs_printed_negative(grid: StatementGrid, year: int) -> Optional[bool]:
    """Whether the statement prints its cost and expense lines negative (True) or positive (False) for `year`, or None
    when it prints none or mixes signs. Lines that can be either sign (income, benefits, gains, credits) are not read.
    With an operating subtotal printed, only the operating costs above it are read: interest and other non-operating
    lines below it are often printed as deductions whatever the convention above."""
    operating = _find_row(grid, INCOME_STATEMENT_SYNONYMS["operating_income"], year)
    signs = {
        row.values[year] < 0 for row in grid.value_rows
        if year in row.values and row.values[year] and COST_LINE.search(row.norm_label)
        and not EITHER_SIGN_LINE.search(row.norm_label) and (operating is None or row.index < operating.index)
    }
    return signs.pop() if len(signs) == 1 else None


def percent_difference(a: float, b: float) -> float:
    base = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / base * 100.0


# ==============================================================================
# 4. Per-Statement Field Extraction
# ==============================================================================
def _extract_income_fields(grid: StatementGrid, year: int) -> Dict[str, Tuple[float, StatementRow]]:
    found: Dict[str, Tuple[float, StatementRow]] = {}
    for fname, patterns in INCOME_STATEMENT_SYNONYMS.items():
        row = _find_row(grid, patterns, year)
        if row is not None:
            value = _scaled(grid, row.values[year])
            found[fname] = (abs(value) if fname == "interest_expense" else value, row)
    if "net_income_attributable" in found and "net_income_total" in found and not _attributable_ties_out(
            grid, year, found["net_income_attributable"][0], found["net_income_total"][0]):
        del found["net_income_attributable"]
    # A bare "Total" under a heading that is the top-line caption itself ("Net sales and revenues") is the top line,
    # unless the statement prints an explicit total revenue line. It must sit above every cost line and be no smaller
    # than the sales line it replaces: a smaller total, or one under a cost heading, is a breakdown.
    explicit_total = "revenue" in found and found["revenue"][1].norm_label.startswith("total")
    first_cost = next((r.index for r in grid.rows if COST_LINE.search(r.norm_label)), None)
    bare_total = next((
        r for r in grid.value_rows
        if r.norm_label == "total" and year in r.values and r.section and TOP_LINE_HEADING.match(r.section)
        and (first_cost is None or r.index < first_cost)
    ), None)
    if bare_total is not None and not explicit_total:
        value = _scaled(grid, bare_total.values[year])
        if "revenue" not in found or value >= found["revenue"][0]:
            found["revenue"] = (value, bare_total)
    shares = _diluted_share_readings(grid, year)
    if shares is not None:
        found["diluted_weighted_shares"] = (shares[0][0], shares[1])
    return found


def _diluted_share_readings(grid: StatementGrid, year: int) -> Optional[Tuple[List[float], StatementRow]]:
    """The readings of the statement's diluted share count for `year` (`_share_readings`) and its row, or None."""
    row = _find_diluted_shares_row(grid, year)
    readings = _share_readings(grid, row.values[year], f"{row.section or ''} {row.norm_label}") if row else []
    return (readings, row) if readings else None


def _extract_cash_flow_fields(grid: StatementGrid, year: int) -> Dict[str, Tuple[float, StatementRow]]:
    found: Dict[str, Tuple[float, StatementRow]] = {}
    # The operating total bounds the operating section, whichever wording names it.
    ocf_idx = next(
        (i for i in (grid.index_of(p) for p in CASH_FLOW_SYNONYMS["operating_cash_flow"]) if i is not None), None
    )
    for fname, patterns in CASH_FLOW_SYNONYMS.items():
        # Operating adjustments must come from the operating section (above the OCF subtotal).
        end = ocf_idx if fname in ("depreciation_amortization", "stock_based_compensation", "deferred_income_taxes") else None
        start = ocf_idx if fname == "capital_expenditures" else None
        row = _find_row(grid, patterns, year, start=start, end=end)
        if row is not None:
            value = _scaled(grid, row.values[year])
            if fname == "capital_expenditures":
                value = abs(value)
            found[fname] = (value, row)
    # Depreciation and amortization of intangibles printed as two rows: the charge is their sum.
    if "depreciation_amortization" in found and "amortiz" not in found["depreciation_amortization"][1].norm_label:
        depreciation, dep_row = found["depreciation_amortization"]
        amortization = _find_row(grid, [AMORTIZATION_ROW], year, end=ocf_idx)
        if amortization is not None:
            found["depreciation_amortization"] = (
                depreciation + _scaled(grid, amortization.values[year]), [dep_row, amortization]
            )
    return found


def _extract_balance_fields(grid: StatementGrid, year: int) -> Dict[str, Tuple[float, Any]]:
    found: Dict[str, Tuple[float, Any]] = {}
    ta_idx = grid.index_of(BALANCE_SHEET_SYNONYMS["total_assets"][0])
    tcl_idx = grid.index_of(BALANCE_SHEET_SYNONYMS["current_liabilities"][0])
    tl_idx = grid.index_of(BALANCE_SHEET_SYNONYMS["total_liabilities"][0])

    for fname, patterns in BALANCE_SHEET_SYNONYMS.items():
        start = end = None
        if fname in ("cash_and_equivalents", "accounts_receivable", "inventories"):
            end = ta_idx
        elif fname in ("accounts_payable",):
            start = ta_idx
        row = _find_row(grid, patterns, year, start=start, end=end)
        if row is not None:
            found[fname] = (_scaled(grid, row.values[year]), row)

    # Liquid marketable securities: sum every current / non-current securities row in the asset section.
    sec_rows = []
    for row in grid.value_rows:
        if ta_idx is not None and row.index >= ta_idx:
            break
        if year in row.values and any(re.search(p, row.norm_label) for p in SECURITIES_PATTERNS):
            sec_rows.append(row)
    found["marketable_securities"] = (round(sum(_scaled(grid, r.values[year]) for r in sec_rows), 4), sec_rows)

    # Debt: classify by position relative to the "Total current liabilities" subtotal.
    liab_start = ta_idx if ta_idx is not None else -1
    liab_end = tl_idx
    if liab_end is None:
        # No "Total liabilities" subtotal: liabilities end at the equity / commitments section,
        # never at a combined "Liabilities and stockholders' equity" caption.
        search_from = tcl_idx if tcl_idx is not None else liab_start
        liab_end = next(
            (
                r.index for r in grid.rows
                if r.index > search_from
                and "liabilit" not in r.norm_label
                and re.search(r"equity|deficit|commitments and contingencies", r.norm_label)
            ),
            None,
        )
    st_rows, lt_rows = [], []
    for row in grid.value_rows:
        if row.index <= liab_start or (liab_end is not None and row.index >= liab_end):
            continue
        if year not in row.values:
            continue
        if not DEBT_ROW_PATTERN.search(row.norm_label) or DEBT_ROW_EXCLUDE.search(row.norm_label):
            continue
        if tcl_idx is not None and row.index < tcl_idx:
            st_rows.append(row)
        else:
            lt_rows.append(row)
    found["short_term_debt"] = (round(sum(abs(_scaled(grid, r.values[year])) for r in st_rows), 4), st_rows)
    found["long_term_debt"] = (round(sum(abs(_scaled(grid, r.values[year])) for r in lt_rows), 4), lt_rows)

    shares = _period_end_shares(grid, year)
    if shares is not None:
        found["period_end_shares_outstanding"] = (shares[0][0], shares[1])
    return found


def _period_end_shares(grid: StatementGrid, year: int) -> Optional[Tuple[List[float], StatementRow]]:
    """The readings of the period-end shares outstanding for `year` in the common stock captions (`SHARES_OUTSTANDING_*`
    forms; `_share_readings`) and the first caption's row, or None.

    A filer with several classes of common stock prints one caption per class ("Class A — 281 and 290 shares
    outstanding", "Class B — 1,202 and 1,186 shares outstanding"): the count is their sum. Preferred and treasury
    captions are no common shares outstanding.
    """
    def number(text: str) -> float:
        return float(text.replace(",", ""))

    counts: List[Tuple[float, StatementRow]] = []
    for row in grid.rows:
        label = row.norm_label
        if NOT_COMMON_SHARES_CAPTION.search(label):
            continue
        m = SHARES_OUTSTANDING_CAPTION.search(label) or SHARES_OUTSTANDING_AFTER_LABEL.search(label)
        if m:
            if len(grid.periods) < 2:
                return None
            share_map = dict(zip(grid.periods[:2], (number(m.group(1)), number(m.group(2)))))
        else:
            share_map = {int(y): number(n) for n, y in SHARES_OUTSTANDING_AS_OF.findall(label)}
            if not share_map:
                continue
        if year not in share_map:
            return None
        counts.append((share_map[year], row))
    if not counts:
        return None
    first = counts[0][1]
    readings = _share_readings(grid, sum(count for count, _ in counts), first.norm_label)
    return (readings, first) if readings else None


def _debt_without_finance_leases(
    found: Dict[str, Tuple[float, Any]], notes: List[StatementGrid]
) -> Optional[Dict[str, Tuple[float, StatementRow, StatementGrid]]]:
    """Debt due within a year and later without the finance leases the balance-sheet debt lines merge in.

    Taken from a debt table whose "Total debt and finance leases" (current, long-term) equals the balance-sheet lines
    (the tie-out also picks the right year's table); its "Total debt" row gives both parts. None when no table ties out.
    """
    current = found.get("short_term_debt", (0.0, []))[0]
    long_term = found.get("long_term_debt", (0.0, []))[0]
    for note in notes:
        with_leases = _find_row(note, [NOTE_DEBT_WITH_FINANCE_LEASES_ROW])
        debt = _find_row(note, [NOTE_TOTAL_DEBT_ROW])
        if with_leases is None or debt is None or len(with_leases.tokens) < 2 or len(debt.tokens) < 2:
            continue
        note_current, note_long_term = (abs(_scaled(note, t)) for t in with_leases.tokens[:2])
        if (abs(note_current - current) <= DEBT_NOTE_TIE_OUT_TOLERANCE
                and abs(note_long_term - long_term) <= DEBT_NOTE_TIE_OUT_TOLERANCE):
            return {
                "short_term_debt": (abs(_scaled(note, debt.tokens[0])), debt, note),
                "long_term_debt": (abs(_scaled(note, debt.tokens[1])), debt, note),
            }
    return None


def _debt_from_notes(
    found: Dict[str, Tuple[float, Any]], year: int, notes: List[StatementGrid], warnings: List[str]
) -> Dict[str, Tuple[float, StatementRow, StatementGrid]]:
    """Debt fields the filing's debt note corrects: finance leases split out of merged debt lines, or the current
    portion of long-term debt a balance sheet does not print. Empty when the balance sheet stands as read."""
    debt_rows = found.get("short_term_debt", (0.0, []))[1] + found.get("long_term_debt", (0.0, []))[1]
    if any(FINANCE_LEASE_LABEL.search(r.norm_label) for r in debt_rows):
        split = _debt_without_finance_leases(found, notes)
        if split is not None:
            return split
        warning = f"FY{year}: debt lines include finance leases and no debt note splits them out."
        if warning not in warnings:
            warnings.append(warning)
        return {}
    current = _current_debt_from_note(found, year, notes)
    return {"short_term_debt": current} if current is not None else {}


def _current_debt_from_note(
    found: Dict[str, Tuple[float, Any]], year: int, notes: List[StatementGrid]
) -> Optional[Tuple[float, StatementRow, StatementGrid]]:
    """The current portion of long-term debt from the debt note, when the balance sheet prints no current debt row.

    Accepted only from a note whose long-term debt equals the balance sheet's for `year` (the tie-out proves it is
    the right table and column); otherwise None and nothing is added.
    """
    st_rows = found.get("short_term_debt", (0.0, []))[1]
    long_term, lt_rows = found.get("long_term_debt", (0.0, []))
    if st_rows or not lt_rows:
        return None
    for note in notes:
        current = _find_row(note, [NOTE_CURRENT_DEBT_ROW], year)
        note_long_term = _find_row(note, [NOTE_LONG_TERM_DEBT_ROW], year)
        if current is None or note_long_term is None:
            continue
        if abs(abs(_scaled(note, note_long_term.values[year])) - long_term) <= DEBT_NOTE_TIE_OUT_TOLERANCE:
            return abs(_scaled(note, current.values[year])), current, note
    return None


# ==============================================================================
# 5. Public Entry Point
# ==============================================================================
def _record(
    target: Dict[int, Dict[str, float]],
    provenance: Dict[str, Dict[str, Any]],
    differences: List[Dict[str, Any]],
    year: int,
    fname: str,
    value: float,
    source: Any,
    grid: StatementGrid,
    statement: str,
):
    """Stores a value under Latest Filing Precedence; logs older-filing disagreements."""
    bucket = target.setdefault(year, {})
    key = f"FY{year}.{fname}"
    if fname in bucket:
        prior = provenance.get(key, {})
        if percent_difference(bucket[fname], value) > CROSS_FILING_TOLERANCE_PCT:
            differences.append({
                "statement": statement,
                "field": fname,
                "fiscal_year": year,
                "latest_filing_year": prior.get("filing_year"),
                "latest_value": bucket[fname],
                "older_filing_year": grid.filing_year,
                "older_value": value,
                "difference_pct": round(percent_difference(bucket[fname], value), 2),
            })
        return
    bucket[fname] = value
    rows = source if isinstance(source, list) else [source]
    provenance[key] = {
        "statement": statement,
        "labels": [r.label for r in rows if r is not None],
        "chunk_id": grid.chunk_id,
        "filing_year": grid.filing_year,
    }


def _open_sums_without_a_row(result: ExtractionResult, balance: Dict[int, Dict[str, float]]) -> None:
    """A line summed over no row at all is a gap, not $0. The newest filing decides: an older one's row for the same
    year may be a line the newer one shows elsewhere."""
    for year, values in balance.items():
        for name in SUMMED_FIELDS:
            entry = result.field_provenance.get(f"FY{year}.{name}")
            if entry is None or entry["labels"]:
                continue
            values.pop(name, None)
            entry["status"] = NO_ROW
            result.cross_filing_differences = [
                d for d in result.cross_filing_differences if (d["fiscal_year"], d["field"]) != (year, name)]


def _is_share_roll_forward(grid: StatementGrid) -> bool:
    text = f"{grid.title or ''} {grid.intro}".lower()
    return bool(re.search(r"\bshares\b", text)) and any(SHARE_ROLL_START.search(r.norm_label) for r in grid.value_rows)


def _cell_number(row: StatementRow, column: int) -> Optional[float]:
    if column >= len(row.cells):
        return None
    token = parse_value_token(row.cells[column])
    return token if isinstance(token, float) else None


def _balance_row_year(row: StatementRow) -> Optional[int]:
    """The fiscal year a "Balance <date>" row closes (a date in the first week of January closes the year before)."""
    m = BALANCE_DATE_ROW.match(row.norm_label)
    if m is None:
        return None
    year = int(m.group("year"))
    return year - 1 if m.group("month").startswith("jan") and int(m.group("day")) <= 7 else year


def _common_share_columns(grid: StatementGrid) -> Tuple[List[int], List[int]]:
    """The columns headed outstanding shares, and the other columns headed common shares (the issued count when the
    company holds treasury stock)."""
    heads = [h.lower() for h in grid.column_heads]
    # A share count column says "shares"; "Share of equity" is a dollar column.
    about_shares = re.search(r"\bshares\b", f"{grid.title or ''} {grid.intro} {heads[0] if heads else ''}".lower())
    columns = [j for j, h in enumerate(heads) if j > 0 and not NOT_COMMON_SHARES_HEAD.search(h)]
    outstanding = [j for j in columns if re.search(r"\boutstanding\b", heads[j]) and (about_shares or "shares" in heads[j])]
    shares = [j for j in columns if re.search(r"\bshares\b", heads[j]) and j not in outstanding]
    return outstanding, shares


def _shares_column(grid: StatementGrid) -> Optional[int]:
    """The period-end share count's column: one headed outstanding, else the one column headed shares. Two columns
    headed shares and none outstanding are an issued and a treasury block (each headed "Shares" under a "Common stock"
    / "Treasury stock" header the grid does not keep) or two share classes, which cannot be told apart: None."""
    outstanding, shares = _common_share_columns(grid)
    return outstanding[0] if outstanding else (shares[0] if len(shares) == 1 else None)


def _outstanding_count(grid: StatementGrid, row: StatementRow, column: int) -> Optional[float]:
    """The shares outstanding the row prints in `column` (`_shares_column`), as printed, or None.

    A column headed outstanding is the count. A common shares column next to treasury stock is the issued count: less
    the treasury share count beside it, and unknown when the treasury stock prints only its cost (a nonzero amount).
    """
    count = _cell_number(row, column)
    if count is None or re.search(r"\boutstanding\b", grid.column_heads[column].lower()):
        return count
    treasury = [j for j, h in enumerate(grid.column_heads) if j > 0 and TREASURY_HEAD.search(h.lower())]
    treasury_shares = [j for j in treasury if TREASURY_SHARES_HEAD.search(grid.column_heads[j].lower())]
    if treasury_shares:
        held = _cell_number(row, treasury_shares[0])
        return None if held is None else count - abs(held)
    return count if all(not _cell_number(row, j) for j in treasury) else None


def _issued_less_treasury(grid: StatementGrid, row: StatementRow, column: int) -> bool:
    """Whether the row's issued count less its treasury count is the outstanding count in `column`: the identity of a
    common-stock share roll-forward, which an award or option roll-forward never prints."""
    heads = [h.lower() for h in grid.column_heads]
    issued = next((j for j, h in enumerate(heads) if j > 0 and re.search(r"\bissued\b", h)), None)
    treasury = next((j for j, h in enumerate(heads) if j > 0 and re.search(r"\btreasury\b", h)), None)
    if issued is None or treasury is None or column in (issued, treasury):
        return False
    counts = [_cell_number(row, j) for j in (issued, treasury, column)]
    return None not in counts and abs(counts[0] - abs(counts[1]) - counts[2]) <= 1.0


def _period_end_shares_from_notes(
    notes: List[StatementGrid], year: int, diluted: Optional[float], warnings: List[str]
) -> Optional[Tuple[float, StatementRow, StatementGrid]]:
    """The period-end share count a supporting note prints for `year`, in millions, or None.

    Accepted near the year's diluted count (`PERIOD_END_TO_DILUTED`), in the first unit that puts it there. Without one,
    only a row where issued less treasury is outstanding proves the common shares outstanding (an award roll-forward
    prints the same balance rows). An equity statement whose share columns cannot be told apart is warned about.
    """
    for grid in notes:
        if _shares_column(grid) is None and len(_common_share_columns(grid)[1]) > 1 and any(
                _balance_row_year(r) == year for r in grid.value_rows):
            warning = (f"FY{year}: an equity statement prints several share-count columns (issued and treasury, or "
                       "share classes) and none headed outstanding; its count is not used.")
            if warning not in warnings:
                warnings.append(warning)
    if not diluted:
        for grid in notes:
            column = _shares_column(grid)
            for row in grid.value_rows if column is not None else []:
                if _balance_row_year(row) == year and _issued_less_treasury(grid, row, column):
                    value = _table_shares(grid, _cell_number(row, column), row.norm_label, grid.column_heads[column])
                    return (value, row, grid) if value is not None else None
        return None
    for grid in notes:
        column = _shares_column(grid)
        for row in grid.value_rows if column is not None else []:
            count = _outstanding_count(grid, row, column) if _balance_row_year(row) == year else None
            if count is not None:
                value = next((r for r in _share_readings(grid, count, row.norm_label, grid.column_heads[column])
                              if r and _near_period_end(diluted, r)), None)
                if value is not None:
                    return value, row, grid
        if year not in grid.periods:
            continue
        roll_forward = _is_share_roll_forward(grid)
        for row in grid.value_rows:
            if year not in row.values:
                continue
            if not (SHARES_OUTSTANDING_AT.search(row.norm_label) or (roll_forward and SHARE_ROLL_END.search(row.norm_label))):
                continue
            value = next((r for r in _share_readings(grid, row.values[year], row.norm_label)
                          if r and _near_period_end(diluted, r)), None)
            if value is not None:
                return value, row, grid
    return None


def _diluted_shares_from_notes(
    notes: List[StatementGrid], year: int, period_end: Optional[float]
) -> Optional[Tuple[float, StatementRow, StatementGrid]]:
    """The diluted weighted share count an EPS note prints for `year`, in millions, in the first unit that puts it near
    the year's period-end count (`PERIOD_END_TO_DILUTED`), or None."""
    revenue = [re.compile(p) for p in INCOME_STATEMENT_SYNONYMS["revenue"]]
    for grid in notes:
        if year not in grid.periods:
            continue
        rows = grid.value_rows
        if not any(EPS_ROW.search(f"{r.section or ''} {r.norm_label}") for r in rows):  # "Basic" under "... per share"
            continue
        if any(rx.search(r.norm_label) for r in rows for rx in revenue):
            continue
        counts = [r for r in rows if year in r.values and not NOT_A_SHARE_COUNT.search(r.norm_label)
                  and not _is_per_share_amount(r)]
        named = [r for r in counts if DILUTED_SHARE_ROW.search(r.norm_label)]
        under_heading = [r for r in counts if SHARE_COUNT_ROW.search(r.norm_label) and "dilut" in (r.section or "")]
        row = named[0] if named else (under_heading[-1] if under_heading else None)
        if row is not None:
            readings = _share_readings(grid, row.values[year], f"{row.section or ''} {row.norm_label}")
            value = next((r for r in readings if _near_period_end(r, period_end)), None)
            return (value, row, grid) if value is not None else None
        # A diluted and a basic column under each year: the last share-count row, read in the diluted column.
        diluted = [j for j in grid.period_columns.get(year, []) if "dilut" in grid.column_heads[j].lower()]
        share_rows = [r for r in rows if SHARE_COUNT_ROW.search(r.norm_label) and not NOT_A_SHARE_COUNT.search(r.norm_label)]
        if diluted and share_rows:
            count = _cell_number(share_rows[-1], diluted[0])
            if count is not None:
                readings = _share_readings(grid, count, share_rows[-1].norm_label, grid.column_heads[diluted[0]])
                value = next((r for r in readings if _near_period_end(r, period_end)), None)
                return (value, share_rows[-1], grid) if value is not None else None
    return None


def _note_divisor(grid: StatementGrid, statement_divisor: Optional[float]) -> float:
    """The divisor that puts a note's amounts in $ millions: the unit the note states, else the unit of the same
    filing's statements (a note printed without a unit caption shares the statements' unit)."""
    text = " ".join([grid.title or "", grid.intro] + grid.column_heads).lower()
    if grid.scale_divisor != 1.0 or NOTE_UNIT_WORDS.search(text) or statement_divisor is None:
        return grid.scale_divisor
    return statement_divisor


def _note_line(
    notes: List[StatementGrid], year: int, patterns: List[str], statement_divisor: Optional[float] = None
) -> Optional[Tuple[float, StatementRow, StatementGrid]]:
    """The first note line matching `patterns` (pattern order) with a value for `year`, as a positive amount in $M
    (`_note_divisor`). A table with a revenue line is a segment or statement table, and a reconciliation's lines are
    reconciling items (the part not already inside segment profit): neither is the note."""
    revenue = [re.compile(p) for p in INCOME_STATEMENT_SYNONYMS["revenue"]]
    candidates = [g for g in notes if year in g.periods
                  and not re.search(r"reconcil", f"{g.title or ''} {g.intro}", re.IGNORECASE)
                  and not any(rx.search(r.norm_label) for r in g.value_rows for rx in revenue)]
    for pattern in patterns:
        rx = re.compile(pattern)
        for grid in candidates:
            for row in grid.value_rows:
                if year in row.values and rx.search(row.norm_label):
                    return round(abs(row.values[year]) / _note_divisor(grid, statement_divisor), 4), row, grid
    return None


def _equity_statement_flow(
    notes: List[StatementGrid], year: int, patterns: List[str], statement_divisor: Optional[float] = None
) -> Optional[Tuple[float, StatementRow, StatementGrid]]:
    """A flow an equity statement prints between the balance rows that open and close `year` (stock compensation),
    read in its "Total" column, else as the row's one non-zero number; a positive amount in $M (`_note_divisor`)."""
    for grid in notes:
        closing = next((r.index for r in grid.value_rows if _balance_row_year(r) == year), None)
        if closing is None:
            continue
        opening = max((r.index for r in grid.value_rows if r.index < closing and _balance_row_year(r)), default=-1)
        total = next((j for j, h in enumerate(grid.column_heads) if j > 0 and h.strip().lower().startswith("total")), None)
        for pattern in patterns:
            for row in grid.value_rows:
                if not opening < row.index < closing or not re.search(pattern, row.norm_label):
                    continue
                numbers = [n for n in (_cell_number(row, j) for j in range(1, len(row.cells))) if n]
                value = _cell_number(row, total) if total is not None else (numbers[0] if len(numbers) == 1 else None)
                if value:
                    return round(abs(value) / _note_divisor(grid, statement_divisor), 4), row, grid
    return None


def _trade_payables_from_notes(
    notes: List[StatementGrid], year: int, combined: float
) -> Optional[Tuple[float, StatementRow, StatementGrid]]:
    """Trade payables from the note that breaks down a combined payables line: a table printing that line's total
    for `year` and a payables row below it. None when no note ties out."""
    tolerance = max(0.5, 0.001 * abs(combined))
    for grid in notes:
        if year not in grid.periods:
            continue
        values = [abs(_scaled(grid, r.values[year])) for r in grid.value_rows if year in r.values]
        if not any(abs(v - abs(combined)) <= tolerance for v in values):
            continue
        for row in grid.value_rows:
            if year in row.values and TRADE_PAYABLES_ROW.search(row.norm_label):
                value = abs(_scaled(grid, row.values[year]))
                if value < abs(combined) - tolerance:
                    return value, row, grid
    return None


def _split_trade_payables(
    result: "ExtractionResult", balance: Dict[int, Dict[str, float]], years: List[int], notes: List[StatementGrid]
) -> None:
    """Replaces a combined "payables and accrued liabilities" value with the trade payables its note prints."""
    for year in years:
        combined = balance.get(year, {}).get("accounts_payable")
        key = f"FY{year}.accounts_payable"
        labels = result.field_provenance.get(key, {}).get("labels") or [""]
        if combined is None or not COMBINED_PAYABLES.search(normalize_label(labels[0])):
            continue
        filing_year = result.field_provenance[key].get("filing_year")
        found = _trade_payables_from_notes([n for n in notes if n.filing_year == filing_year], year, combined)
        if found is None:
            result.warnings.append(
                f"FY{year}: accounts payable ({combined:,.1f}) includes accrued liabilities; no note splits them out."
            )
            continue
        value, row, grid = found
        balance[year]["accounts_payable"] = value
        result.field_provenance[key] = {
            "statement": "supporting_note", "labels": [row.label], "chunk_id": grid.chunk_id, "filing_year": grid.filing_year,
        }


def _near_period_end(diluted: float, period_end: Optional[float]) -> bool:
    """Whether a diluted count sits near the year's period-end count (`PERIOD_END_TO_DILUTED`); True without one."""
    low, high = PERIOD_END_TO_DILUTED
    return not period_end or (bool(diluted) and low <= period_end / diluted <= high)


def _provenance_grid(
    result: "ExtractionResult", statements: Dict[str, List[StatementGrid]], key: str
) -> Optional[StatementGrid]:
    """The statement grid a recorded value was read from, or None (a value from a note)."""
    source = result.field_provenance.get(key, {})
    return next((g for g in statements.get(source.get("statement"), [])
                 if g.chunk_id == source.get("chunk_id") and g.filing_year == source.get("filing_year")), None)


def _reconcile_share_counts(
    result: "ExtractionResult",
    annual: Dict[int, Dict[str, float]],
    balance: Dict[int, Dict[str, float]],
    years: List[int],
    statements: Dict[str, List[StatementGrid]],
) -> None:
    """The statements' diluted and period-end counts must sit near each other (`PERIOD_END_TO_DILUTED`). When they do
    not, a count whose unit only its size decided (`_share_unit`) is read in the other unit that puts it near the
    other count, if exactly one does and leaves at least `MIN_MOVED_SHARE_COUNT_MILLIONS`. Otherwise a period-end
    count from a caption naming a share class that sits far below the diluted count is dropped: it counts only some
    of the classes (the other classes' captions were not read). Any other disagreement drops the diluted count: it is
    not a share count (a per-share amount, or a count in a unit it was not printed in)."""
    for year in years:
        diluted = annual.get(year, {}).get("diluted_weighted_shares")
        period_end = balance.get(year, {}).get("period_end_shares_outstanding")
        if diluted is None or _near_period_end(diluted, period_end):
            continue
        agreeing = []
        diluted_grid = _provenance_grid(result, statements, f"FY{year}.diluted_weighted_shares")
        found = _diluted_share_readings(diluted_grid, year) if diluted_grid else None
        if found and _share_unit(diluted_grid, f"{found[1].section or ''} {found[1].norm_label}")[0] == "size":
            agreeing += [(d, period_end) for d in found[0][1:] if _near_period_end(d, period_end)]
        period_end_grid = _provenance_grid(result, statements, f"FY{year}.period_end_shares_outstanding")
        found = _period_end_shares(period_end_grid, year) if period_end_grid else None
        if found and _share_unit(period_end_grid, found[1].norm_label)[0] == "size":
            agreeing += [(diluted, p) for p in found[0][1:] if _near_period_end(diluted, p)]
        agreeing = [pair for pair in agreeing if min(pair) >= MIN_MOVED_SHARE_COUNT_MILLIONS]
        if len(agreeing) == 1:
            annual[year]["diluted_weighted_shares"], balance[year]["period_end_shares_outstanding"] = agreeing[0]
            result.warnings.append(
                f"FY{year}: diluted ({diluted:,.1f}M) and period-end ({period_end:,.1f}M) share counts are read in the "
                f"units that make them agree ({agreeing[0][0]:,.4f}M, {agreeing[0][1]:,.4f}M)."
            )
            continue
        if period_end < diluted and found and SHARE_CLASS_CAPTION.search(found[1].norm_label):
            del balance[year]["period_end_shares_outstanding"]
            result.field_provenance.pop(f"FY{year}.period_end_shares_outstanding", None)
            result.warnings.append(
                f"FY{year}: period-end share count ({period_end:,.1f}M) is far below the diluted count "
                f"({diluted:,.1f}M), as a count of some share classes only is; not used."
            )
            continue
        del annual[year]["diluted_weighted_shares"]
        result.field_provenance.pop(f"FY{year}.diluted_weighted_shares", None)
        result.warnings.append(
            f"FY{year}: diluted share count ({diluted:,.1f}M) is far from the period-end count ({period_end:,.1f}M); "
            "not used."
        )


def _note_line_out_of_bounds(
    fname: str, value: float, annual: Dict[str, float], balance: Dict[str, float]
) -> Optional[str]:
    """Why a line read from a note is not the size of the company's own figures for the year, or None.

    Stock-based compensation is part of the year's costs and expenses (revenue less operating income), else at most
    total assets; gross interest stays below `NOTE_INTEREST_TO_TOTAL_ASSETS` of total assets. Real companies sit far
    inside both (loss-making software paying half its revenue in stock, a levered issuer); a note read in the wrong
    unit, a thousand times too large, does not.
    """
    revenue, operating_income = annual.get("revenue"), annual.get("operating_income")
    total_assets = balance.get("total_assets")
    if fname == "stock_based_compensation":
        costs = revenue - operating_income if revenue is not None and operating_income is not None else 0.0
        if costs > 0:  # operating gains can lift operating income above revenue
            return f"above the year's costs and expenses ({costs:,.1f})" if value > costs else None
        if total_assets:
            return f"above total assets ({total_assets:,.1f})" if value > total_assets else None
    if fname == "interest_expense" and total_assets:
        limit = NOTE_INTEREST_TO_TOTAL_ASSETS * total_assets
        return f"above {NOTE_INTEREST_TO_TOTAL_ASSETS:.0%} of total assets ({limit:,.1f})" if value > limit else None
    return None


def _fill_from_supporting_notes(
    result: "ExtractionResult",
    annual: Dict[int, Dict[str, float]],
    balance: Dict[int, Dict[str, float]],
    years: List[int],
    notes: List[StatementGrid],
    statement_divisors: Optional[Dict[Optional[int], float]] = None,
) -> None:
    """Values the statements do not print, from the filing's own supporting notes (latest filing first). A note line
    is read in the unit of its filing's statements when it states none (`statement_divisors`) and must be the size of
    the company's own figures (`_note_line_out_of_bounds`)."""
    _split_trade_payables(result, balance, years, notes)
    filing_years = sorted({n.filing_year for n in notes if n.filing_year is not None}, reverse=True)
    for year in years:
        for fname, patterns in NOTE_LINE_PATTERNS.items():
            if fname in annual.get(year, {}):
                continue
            for filing_year in filing_years:
                filing_notes = [n for n in notes if n.filing_year == filing_year]
                divisor = (statement_divisors or {}).get(filing_year)
                found = _note_line(filing_notes, year, patterns, divisor)
                if found is None and fname == "stock_based_compensation":
                    found = _equity_statement_flow(filing_notes, year, patterns, divisor)
                reason = _note_line_out_of_bounds(fname, found[0], annual.get(year, {}), balance.get(year, {})) if found else None
                if reason:
                    result.warnings.append(f"FY{year}: {fname} from a note ({found[0]:,.1f}) is {reason}; not used.")
                    continue
                if found is not None:
                    value, row, grid = found
                    _record(annual, result.field_provenance, result.cross_filing_differences,
                            year, fname, value, row, grid, "supporting_note")
                    break
    for year in years:  # diluted first: the period-end count is checked against it
        if "diluted_weighted_shares" in annual.get(year, {}):
            continue
        period_end = balance.get(year, {}).get("period_end_shares_outstanding")
        for filing_year in filing_years:
            found = _diluted_shares_from_notes([n for n in notes if n.filing_year == filing_year], year, period_end)
            if found is not None:
                value, row, grid = found
                _record(annual, result.field_provenance, result.cross_filing_differences,
                        year, "diluted_weighted_shares", value, row, grid, "supporting_note")
                break
    for year in years:
        if "period_end_shares_outstanding" in balance.get(year, {}):
            continue
        diluted = annual.get(year, {}).get("diluted_weighted_shares")
        for filing_year in sorted({n.filing_year for n in notes if n.filing_year is not None}, reverse=True):
            found = _period_end_shares_from_notes(
                [n for n in notes if n.filing_year == filing_year], year, diluted, result.warnings)
            if found is not None:
                value, row, grid = found
                _record(balance, result.field_provenance, result.cross_filing_differences,
                        year, "period_end_shares_outstanding", value, row, grid, "supporting_note")
                break


def extract_audit_inputs(
    statements: Dict[str, List[StatementGrid]],
    fiscal_year: int,
    target_years: Optional[List[int]] = None,
    debt_notes: Optional[List[StatementGrid]] = None,
    supporting_notes: Optional[List[StatementGrid]] = None,
) -> ExtractionResult:
    """
    Extracts audit inputs from parsed statement grids.

    Args:
        statements: {"income_statement": [...], "balance_sheet": [...], "cash_flow": [...]},
                    each list ordered newest filing first.
        fiscal_year: Anchor (latest) fiscal year of the audit.
        target_years: Desired contiguous window (defaults to the three years ending at fiscal_year).
        debt_notes: Debt note tables of the same filings (`build_note_grids`); a balance sheet takes from its own
                    filing's note the current portion of long-term debt it does not print, or its debt without the
                    finance leases its debt lines merge in.
        supporting_notes: Other note tables of the same filings (`build_note_grids` over `fetch_supporting_tables`);
                    a value missing from the statements is taken from one whose structure checks out.
    """
    target_years = sorted(target_years or [fiscal_year - 2, fiscal_year - 1, fiscal_year])
    result = ExtractionResult(fiscal_year=fiscal_year)
    annual: Dict[int, Dict[str, float]] = {}
    balance: Dict[int, Dict[str, float]] = {}

    candidate_years = sorted(set(target_years) | {fiscal_year - 1})
    extractors = {
        "income_statement": (_extract_income_fields, annual),
        "cash_flow": (_extract_cash_flow_fields, annual),
        "balance_sheet": (_extract_balance_fields, balance),
    }
    for statement, (extract_fn, target) in extractors.items():
        for grid in statements.get(statement, []):
            for year in candidate_years:
                if year not in grid.periods:
                    continue
                found = extract_fn(grid, year)
                from_notes = {}
                if statement == "balance_sheet":
                    notes = [n for n in debt_notes or [] if n.filing_year == grid.filing_year]
                    from_notes = _debt_from_notes(found, year, notes, result.warnings)
                for fname, (value, source) in found.items():
                    if fname in from_notes:
                        value, source, note = from_notes[fname]
                        _record(target, result.field_provenance, result.cross_filing_differences,
                                year, fname, value, source, note, "debt_note")
                        continue
                    _record(target, result.field_provenance, result.cross_filing_differences,
                            year, fname, value, source, grid, statement)

    _open_sums_without_a_row(result, balance)
    _reconcile_share_counts(result, annual, balance, candidate_years, statements)
    # A note without a unit caption shares its filing's statements' unit (the income statement's first).
    statement_divisors: Dict[Optional[int], float] = {}
    for statement in ("income_statement", "balance_sheet", "cash_flow"):
        for grid in statements.get(statement, []):
            statement_divisors.setdefault(grid.filing_year, grid.scale_divisor)
    _fill_from_supporting_notes(result, annual, balance, candidate_years, supporting_notes or [], statement_divisors)

    # Derived per-year fields
    for year, vals in annual.items():
        ni = vals.get("net_income_attributable", vals.get("net_income_total"))
        if ni is not None:
            vals["net_income"] = ni
        if vals.get("net_income_total") is None and vals.get("net_income_cf") is not None:
            vals["net_income_total"] = vals["net_income_cf"]
        # Filers present the tax line either expense-positive or benefit-positive regardless of its label
        # ("Provision for income taxes" shown as (19,087)). Orient it with pretax - tax ~= net income when the turned
        # reading ties out and the printed one does not. Discontinued operations or equity income below the tax line
        # leave neither reading tied: then the statement's sign convention decides (costs printed negative make a
        # negative tax an expense), a positive tax stands without one, and a negative tax without one is dropped.
        tax, pretax, ni_total = vals.get("income_tax_expense"), vals.get("pretax_income"), vals.get("net_income_total")
        if tax and pretax is not None and ni_total is not None:
            tolerance = max(1.0, TAX_SIGN_TIE_PCT / 100.0 * abs(ni_total))
            if abs(pretax + tax - ni_total) <= tolerance < abs(pretax - tax - ni_total):
                vals["income_tax_expense"] = -tax
                result.warnings.append(
                    f"FY{year}: income tax line is presented benefit-positive; normalized to expense-positive "
                    f"({-tax:,.1f})."
                )
            elif abs(pretax - tax - ni_total) > tolerance and abs(pretax + tax - ni_total) > tolerance:
                tax_grid = _provenance_grid(result, statements, f"FY{year}.income_tax_expense")
                costs_negative = _costs_printed_negative(tax_grid, year) if tax_grid is not None else None
                if costs_negative:
                    vals["income_tax_expense"] = -tax
                    result.warnings.append(
                        f"FY{year}: income tax line ({tax:,.1f}) follows the statement's costs-negative presentation; "
                        f"normalized to expense-positive ({-tax:,.1f})."
                    )
                elif costs_negative is None and tax < 0:
                    del vals["income_tax_expense"]
                    result.field_provenance.pop(f"FY{year}.income_tax_expense", None)
                    result.warnings.append(
                        f"FY{year}: income tax line ({tax:,.1f}) ties to net income under neither sign and the "
                        "statement's sign convention is unclear (an expense printed negative or a benefit); not used."
                    )

    # Share counts on the balance sheet record: weighted diluted (income statement) + period-end (caption).
    for year, bs in balance.items():
        diluted = annual.get(year, {}).get("diluted_weighted_shares")
        if diluted is not None:
            bs["weighted_diluted_shares"] = diluted
        mezz = bs.get("redeemable_noncontrolling_interests") or 0.0
        if mezz:
            bs["noncontrolling_interests"] = round((bs.get("noncontrolling_interests") or 0.0) + mezz, 4)

    result.annual = annual
    result.balance = balance

    # Contiguous window ending at fiscal_year where all required annual fields exist.
    years: List[int] = []
    for yr in sorted(target_years, reverse=True):
        vals = annual.get(yr, {})
        if all(vals.get(f) is not None for f in REQUIRED_ANNUAL_FIELDS):
            years.insert(0, yr)
        else:
            missing = [f for f in REQUIRED_ANNUAL_FIELDS if vals.get(f) is None]
            if yr == fiscal_year or not years:
                result.missing_fields.extend(f"FY{yr}.{m}" for m in missing)
            else:
                result.warnings.append(f"FY{yr} excluded from the audit window (missing: {', '.join(missing)}).")
            break
    result.years = years

    latest_bs = balance.get(fiscal_year, {})
    for f in REQUIRED_BALANCE_FIELDS:
        if latest_bs.get(f) is None:
            result.missing_fields.append(f"FY{fiscal_year}.balance_sheet.{f}")
    if all(latest_bs.get(f) is None for f in SHARE_COUNT_FIELDS):
        result.missing_fields.append(f"FY{fiscal_year}.share_count (weighted diluted or period-end)")
    elif latest_bs.get("weighted_diluted_shares") is None:
        result.warnings.append(f"FY{fiscal_year}: weighted diluted shares not found; period-end count only.")
    for f in LATEST_YEAR_FIELDS:
        latest = annual.get(fiscal_year, {})
        if latest.get(f) is None and not (f == "gross_profit" and latest.get("cost_of_revenue") is not None):
            result.missing_fields.append(f"FY{fiscal_year}.{f}")
    for f in ["current_assets", "current_liabilities"]:
        if latest_bs.get(f) is None:
            result.missing_fields.append(f"FY{fiscal_year}.balance_sheet.{f}")

    # Clean presentation tables and citations from the newest filing of each statement.
    for statement, grids in statements.items():
        if grids:
            result.clean_tables[statement] = render_clean_statement(grids[0])
        for g in grids:
            if g.chunk_id:
                result.citations.append({
                    "chunk_id": g.chunk_id,
                    "item": "Item 8",
                    "fiscal_year": g.filing_year,
                    "sub_section": g.title,
                    "statement_type": statement,
                })
    return result


def build_note_grids(payloads: List[Dict[str, Any]]) -> List[StatementGrid]:
    """
    Parses retrieved footnote tables; a note may have year columns or other ones ("Current", "Long-Term").

    A note printing each year once per block (plans, segments, months) is skipped: its values are the first block,
    a part of the company rather than its total.
    """
    grids = []
    for p in payloads:
        grid = parse_statement_table(p.get("table_markdown") or "", chunk_id=p.get("chunk_id"), filing_year=p.get("fiscal_year"))
        if grid.value_rows and not grid.repeated_years:
            grids.append(grid)
    return grids


def build_statement_grids(tables: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[StatementGrid]]:
    """Parses retrieved table payloads ({statement: [TableChunkResult dicts]}) into StatementGrids."""
    grids: Dict[str, List[StatementGrid]] = {}
    for statement, payloads in tables.items():
        parsed = []
        for p in payloads:
            md = p.get("table_markdown") or ""
            grid = parse_statement_table(md, chunk_id=p.get("chunk_id"), filing_year=p.get("fiscal_year"))
            if grid.periods and grid.value_rows:
                parsed.append(grid)
            else:
                logger.warning(
                    f"build_statement_grids: could not detect periods in {statement} chunk {p.get('chunk_id')}"
                )
        grids[statement] = parsed
    return grids
