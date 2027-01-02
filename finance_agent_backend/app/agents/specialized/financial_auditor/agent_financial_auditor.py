"""Financial Auditor & Statement Analyst Agent.

Deterministic-first audit of 10-K financial statements (Item 8):

1. Code fetches the income statement, balance sheet and cash flow tables for the target filing (plus up to two
   prior filings), parses them, maps line items with generic US-GAAP synonyms, checks accounting identities and
   computes a baseline audit — no LLM involved.
2. A line that could not be read is a named gap and the rest of the audit stands. Without revenue for the target year
   and the year before there is no audit, and the run says why; no model ever supplies a statement figure.
3. One tool-free judge call reads the statements, the footnote tables and the baseline, and proposes cited input
   corrections, one-off adjustments and restatement notes. Each module's verify screens them, and the audit is
   re-run on what survives. Whether a one-off raised or lowered profit and where it sits is read from the filing.
4. One write call explains the final audit in the five-paragraph auditor summary; a figure check removes sentences
   whose numbers the final audit does not contain, and a code-written summary fills an empty reply.

The final artifact's numbers always come from code.
"""

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from app.agents.pipeline.contract import RunContext, StatusLine, Upstream
from app.agents.shared.llm_call import complete_json, parse_json_content
from app.agents.shared.prompts import render_prompt
from app.agents.specialized.financial_auditor.assemble import (
    assemble_audit,
    assemble_earnings_quality,
    assemble_profitability,
)
from app.agents.specialized.financial_auditor.context import (
    AnnualFinancialInput,
    BalanceSheetInput,
    ExtractionResult,
    PriorBalanceSheetInput,
    add_bought,
    build_note_grids,
    build_statement_grids,
    check_audit_window,
    drop_invalid_values,
    extract_audit_inputs,
    fetch_debt_note_tables,
    fetch_supporting_tables,
    fetch_footnote_tables,
    fetch_statement_tables,
    inputs_are_valid,
    keep_with_gaps,
    read_bought,
    resolve_audit_window,
    validate_audit_inputs,
)
from app.agents.specialized.financial_auditor.context.tagged import extract_tagged
from app.agents.specialized.financial_auditor.findings import rank_findings
from app.agents.specialized.financial_auditor.judge import (
    AuditProposal,
    gather_judge_evidence,
    read_audit_proposal,
    render_judge_prompt,
    target_statement_tables,
)
from app.agents.specialized.financial_auditor.modules.balance_sheet_strength import (
    BalanceSheetResult,
    classify_book_equity,
    measure_balance_sheet,
    measure_solvency,
    screen_balance_sheet_strength,
)
from app.agents.specialized.financial_auditor.modules.capital_allocation import (
    measure_capital_intensity,
    measure_capital_returns,
    measure_share_count,
    screen_capital_allocation,
)
from app.agents.specialized.financial_auditor.modules.cash_conversion import measure_cash_conversion, screen_cash_conversion
from app.agents.specialized.financial_auditor.modules.earnings_normalization import (
    PLACE_WORDS,
    NormalizationAdjustment,
    OneOffCandidate,
    decide_direction_and_place,
    list_candidates,
    measure_of_profit,
    normalize_earnings,
    screen_cited_adjustments,
    screen_earnings_normalization,
    screen_normalization_adjustments,
)
from app.agents.specialized.financial_auditor.modules.financial_history import build_financial_history
from app.agents.specialized.financial_auditor.modules.margins_and_costs import measure_cost_structure, screen_margins_and_costs
from app.agents.specialized.financial_auditor.modules.revenue_quality import screen_revenue_quality
from app.agents.specialized.financial_auditor.modules.statement_integrity import (
    StatementIntegrity,
    apply_input_corrections,
    assess_statement_integrity,
    note_restatements,
    screen_cited_corrections,
    summarize_for_judge,
)
from app.agents.specialized.financial_auditor.modules.tax_quality import (
    latest_tax_rate,
    measure_tax_quality,
    screen_tax_quality,
)
from app.agents.specialized.financial_auditor.modules.working_capital import measure_working_capital, screen_working_capital
from app.agents.specialized.financial_auditor.state_financial_auditor import FinancialAuditOutput, FinancialAuditResult
from app.agents.specialized.financial_auditor.facts import audit_facts
from app.agents.specialized.financial_auditor.unread import name_unread, unknown_lines
from app.agents.specialized.financial_auditor.write import code_summary, render_write_prompt, write_auditor_summary
from app.config import settings
from app.services.ai_gateway import DEFAULT_CHAT_MODEL
from app.services.statement_tree import FilingTree, load_tree

logger = logging.getLogger("finance_agent.agents.financial_auditor")

LLM_MAX_RETRIES = 5
# The corrections and notes take up to 940 tokens in real reports, an answer to a listed amount about 50; 40 can be listed.
JUDGEMENT_MAX_TOKENS = 4_000
WRITE_MAX_TOKENS = 1_500
JUDGE_FAILED_NOTE = "The judge call failed; the audit is the baseline without corrections or one-off adjustments."
# One-offs -> those with their direction and place read from the filing, and the rejected ones with the reason.
DecideOneOffs = Callable[[List[NormalizationAdjustment]], Tuple[List[NormalizationAdjustment], List[Dict[str, Any]]]]
# The tagged extractor with all six layers: tags, position, maths, backup, confidence and the decision on flagged picks.
TAGGED_LAYERS = 6


def build_audit(
    annual_financials: List[AnnualFinancialInput],
    balance_sheet: BalanceSheetInput,
    prior_balance_sheet: Optional[PriorBalanceSheetInput] = None,
    normalization_adjustments: Optional[List[NormalizationAdjustment]] = None,
) -> Dict[str, Any]:
    """The audit checklist: every module after statement_integrity, in MODULES order; returns a FinancialAuditResult dict."""
    check_audit_window(annual_financials, balance_sheet, prior_balance_sheet)

    # financial_history
    history = build_financial_history(annual_financials)
    latest_input = sorted(annual_financials, key=lambda x: x.fiscal_year)[-1]
    latest = history[-1]

    # margins_and_costs, working_capital, revenue_quality
    cost_structure = measure_cost_structure(annual_financials, history)
    working_capital = measure_working_capital(annual_financials)

    # cash_conversion
    prior_total_assets = prior_balance_sheet.total_assets if prior_balance_sheet else None
    cash_conversion = measure_cash_conversion(annual_financials, history, prior_total_assets)

    # tax_quality
    tax_years = measure_tax_quality(annual_financials)
    latest_tax = latest_tax_rate(latest_input)

    # earnings_normalization
    screened = screen_normalization_adjustments(annual_financials, normalization_adjustments)
    normalized = normalize_earnings(annual_financials, history, screened["accepted"])

    # balance_sheet_strength
    balance = measure_balance_sheet(balance_sheet, prior_balance_sheet)
    equity_status = classify_book_equity(balance_sheet.stockholders_equity)
    solvency = measure_solvency(balance, latest, latest_input, equity_status)

    # capital_allocation
    returns = measure_capital_returns(latest, balance, prior_balance_sheet, latest_tax.rate, equity_status)
    capital_intensity = measure_capital_intensity(annual_financials, history)
    share_count = measure_share_count(annual_financials)

    findings = rank_findings([
        *screen_margins_and_costs(history, cost_structure),
        *screen_working_capital(annual_financials, history, working_capital),
        *screen_revenue_quality(annual_financials, history),
        *screen_cash_conversion(history, cash_conversion),
        *screen_tax_quality(annual_financials, tax_years),
        *screen_earnings_normalization(normalized),
        *screen_balance_sheet_strength(balance_sheet),
        *screen_capital_allocation(history, capital_intensity, share_count),
    ])

    result = FinancialAuditResult(
        multi_year_history=history,
        balance_sheet=balance,
        profitability_and_return_ratios=assemble_profitability(latest_tax, equity_status, returns, latest),
        solvency_and_liquidity_ratios=solvency,
        earnings_quality=assemble_earnings_quality(cash_conversion, tax_years, normalized),
        working_capital=working_capital,
        capital_intensity=capital_intensity,
        cost_structure=cost_structure,
        share_count_history=share_count,
        forensic_findings=findings,
        rejected_normalization_adjustments=screened["rejected"],
    )
    logger.info(
        f"build_audit: FY{balance_sheet.fiscal_year} net debt {result.balance_sheet.net_debt}M | "
        f"ROIC {result.profitability_and_return_ratios.roic_pct}% | findings {len(findings)}"
    )
    return result.model_dump()


def build_audit_from_inputs(
    inputs: Dict[str, Any],
    normalization_adjustments: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Validates plain-dict audit inputs (extraction, corrections, gap-fill) and runs `build_audit`."""
    annual_financials, balance_sheet, prior_balance_sheet = validate_audit_inputs(inputs)
    return build_audit(
        annual_financials=annual_financials,
        balance_sheet=balance_sheet,
        prior_balance_sheet=prior_balance_sheet,
        normalization_adjustments=[
            a if isinstance(a, NormalizationAdjustment) else NormalizationAdjustment.model_validate(a)
            for a in (normalization_adjustments or [])
        ],
    )


def describe_refinement(audit: Dict[str, Any]) -> List[str]:
    """One reconciliation-log line per applied or rejected correction and per normalized or rejected one-off."""
    log = []
    for c in audit.get("applied_corrections", []):
        log.append(
            f"Corrected {c['target']} FY{c['fiscal_year']}.{c['field']}: {c.get('previous_value')} -> "
            f"{c['value']} ({c['reason']}; source {c.get('source_chunk_id') or 'n/a'})."
        )
    for c in audit.get("rejected_corrections", []):
        log.append(f"Rejected correction {c.get('target')} FY{c.get('fiscal_year')}.{c.get('field')}: {c.get('rejection')}.")
    for a in audit.get("rejected_normalization_adjustments", []):
        log.append(f"Rejected normalization FY{a.get('fiscal_year')} '{a.get('label')}': {a.get('rejection')}.")
    for year in audit.get("earnings_quality", []):
        for adj in year.get("adjustments", []):
            effect = "added back" if adj["direction"] == "depressed_reported_earnings" else "removed"
            log.append(
                f"Normalized FY{adj['fiscal_year']} {PLACE_WORDS[adj['affects']]}: {effect} '{adj['label']}' "
                f"({adj['amount']:,.1f}M, {adj['direction']}) — {(adj.get('basis') or adj.get('rationale') or 'no rationale given').rstrip('.')}."
            )
    return log


def refine_audit(
    inputs: Dict[str, Any],
    baseline: Dict[str, Any],
    proposal: AuditProposal,
    pool: Dict[str, str],
    sources: Mapping[str, str],
    log: List[str],
    decide_one_offs: DecideOneOffs,
) -> Dict[str, Any]:
    """Screens the judge's proposals (statement_integrity, earnings_normalization) and re-runs the audit on what
    survives; with nothing proposed, or when the re-run rejects the inputs, the baseline stands. The direction and
    place the judge gave a one-off are replaced by `decide_one_offs`. `pool` holds the tables the judge was shown,
    `sources` also those behind the listed one-offs."""
    if not (proposal.corrections or proposal.adjustments):
        log.append("No refinement requested by the auditor; deterministic baseline retained.")
        return baseline
    corrections, rejected_corrections = screen_cited_corrections(proposal.corrections, pool)
    cited, rejected_adjustments = screen_cited_adjustments(proposal.adjustments, sources)
    adjustments, undecided = decide_one_offs(cited)
    rejected_adjustments += undecided
    corrected = apply_input_corrections(inputs, corrections, pool)
    try:
        audit = build_audit_from_inputs(corrected["inputs"], adjustments)
    except Exception as e:
        log.append(f"The corrected inputs failed the audit ({e}); deterministic baseline retained.")
        return baseline
    audit["applied_corrections"] = corrected["applied"]
    audit["rejected_corrections"] = rejected_corrections + corrected["rejected"]
    audit["rejected_normalization_adjustments"] = rejected_adjustments + audit["rejected_normalization_adjustments"]
    log.extend(describe_refinement(audit))
    return audit


class FinancialAuditorAgent:
    """Deterministic-first auditor of multi-year 10-K financial statements."""

    def __init__(self, model_name: str = DEFAULT_CHAT_MODEL, judge_model: Optional[str] = None):
        """`judge_model` answers the judge's question only; `model_name` writes the summary."""
        self.model_name = model_name
        self.judge_model = judge_model or settings.AUDIT_JUDGE_MODEL

    def get_system_prompt(self, listed: bool = False) -> str:
        """`listed`: the task holds a list of possible one-offs to answer, instead of a search for them."""
        return render_prompt("financial_auditor", "prompt_financial_auditor.j2", listed=listed)

    def audit(
        self,
        ticker: str,
        fiscal_year: int,
        available_fiscal_years: Optional[List[int]] = None,
        callbacks: Optional[List[Any]] = None,
    ) -> FinancialAuditOutput:
        """Audits the 10-K statements for `ticker` / `fiscal_year` and returns a validated FinancialAuditOutput."""
        ticker = ticker.upper()
        target_years = resolve_audit_window(fiscal_year, available_fiscal_years)

        tables = fetch_statement_tables(ticker, fiscal_year, available_fiscal_years)
        if not any(tables.values()):
            raise ValueError(
                f"No Item 8 statement tables were found for {ticker} FY{fiscal_year}; the audit needs the income "
                "statement, balance sheet and cash flow statement."
            )
        debt_notes = fetch_debt_note_tables(ticker, fiscal_year, available_fiscal_years)
        supporting = fetch_supporting_tables(ticker, fiscal_year, available_fiscal_years)
        extraction, integrity = self._parse(tables, debt_notes, supporting, ticker, fiscal_year, target_years)

        log: List[str] = []
        inputs = extraction.to_tool_kwargs()
        tree = self._load_tree(ticker, fiscal_year)
        add_bought(inputs, read_bought(tree, fiscal_year))
        baseline = build_audit_from_inputs(inputs)
        logger.info(f"FinancialAuditor {ticker} FY{fiscal_year}: extractor={extraction.extractor}, "
                    f"completeness={integrity.completeness_score}")

        statement_ids = {t["chunk_id"] for t in target_statement_tables(tables, fiscal_year).values()}
        evidence = gather_judge_evidence(
            tables, fiscal_year, extraction, fetch_footnote_tables(ticker, fiscal_year, statement_ids)
        )
        profit, candidates = self._list_one_offs(tree, fiscal_year, extraction)
        query = render_judge_prompt(
            ticker=ticker,
            fiscal_year=fiscal_year,
            audit_years=extraction.years,
            available_fiscal_years=available_fiscal_years,
            inputs=inputs,
            baseline=baseline,
            extraction=extraction,
            integrity=integrity,
            evidence=evidence,
            candidates=candidates,
            profit=profit,
        )
        judge_failed = False
        try:
            raw = parse_json_content(self._run_judgement_llm(query, callbacks, listed=candidates is not None))
        except Exception as e:
            logger.warning(f"FinancialAuditor {ticker} FY{fiscal_year}: judge call failed ({e!r}); baseline kept.")
            log.append(JUDGE_FAILED_NOTE)
            raw, judge_failed = {}, True
        proposal = read_audit_proposal(raw, candidates)
        if proposal.malformed:
            log.append(f"{proposal.malformed} malformed correction / adjustment proposal(s) discarded.")
        if proposal.unanswered and not judge_failed:
            log.append(f"{proposal.unanswered} possible one-off(s) were not judged and stay in earnings.")

        pool = evidence.pool
        # the judge need not have been shown the table behind a listed amount: code took the amount from it
        sources = {**{found.chunk_id: tree.texts.get(found.chunk_id, "") for one in candidates or () for found in one.years.values()},
                   **pool}
        audit = baseline if judge_failed else refine_audit(
            inputs, baseline, proposal, pool, sources, log,
            lambda proposed: self._decide_one_offs(proposed, tree, fiscal_year, sources, extraction),
        )
        restatement_notes = proposal.restatement_notes or note_restatements(extraction, tables)

        # write: the summary is written over the final audit, after every screen.
        facts = audit_facts(audit)
        write_prompt = render_write_prompt(
            ticker=ticker,
            fiscal_year=fiscal_year,
            audit=audit,
            facts=facts,
            reconciliation_log=log,
            restatement_notes=restatement_notes,
        )
        summary = write_auditor_summary(write_prompt, facts, lambda p: self._run_write_llm(p, callbacks),
                                        unknown=unknown_lines(facts, fiscal_year))
        data = {
            "ticker": ticker,
            "fiscal_year": fiscal_year,
            "auditor_summary": (summary.text if summary else "") or code_summary(audit),
            "auditor_summary_slots": summary.template if summary else "",
            "not_read": name_unread(extraction, BalanceSheetResult.model_validate(audit["balance_sheet"])),
            "prose_counts": summary.counts if summary else None,
            "restatement_notes": restatement_notes,
            "citations": [c for c in proposal.citations if c["chunk_id"] in pool],
        }
        assembled = assemble_audit(
            data,
            audit=audit,
            log=log,
            extraction=extraction,
            integrity=integrity,
            prefetched_tables=tables,
        )
        return FinancialAuditOutput.model_validate(assembled)

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    @staticmethod
    def _parse(
        tables: Dict[str, List[Dict[str, Any]]],
        debt_notes: List[Dict[str, Any]],
        supporting: List[Dict[str, Any]],
        ticker: str,
        fiscal_year: int,
        target_years: List[int],
    ) -> Tuple[ExtractionResult, StatementIntegrity]:
        """One extractor for the whole filing, never mixed field by field: the tagged extraction when it is complete,
        else the names extractor over the fetched tables when that is, else the first of the two that can be kept with
        each unread line as a named gap. Raises with the reason when neither can carry an audit."""
        tagged = FinancialAuditorAgent._extract_tagged(ticker, fiscal_year, target_years)
        if tagged is not None:
            drop_invalid_values(tagged)
            tagged_integrity = assess_statement_integrity(tagged)
            if tagged_integrity.is_usable:
                return tagged, tagged_integrity
        names, names_integrity = FinancialAuditorAgent._extract_names(
            tables, debt_notes, supporting, ticker, fiscal_year, target_years, tagged)
        if names is not None:
            if names_integrity.is_usable and inputs_are_valid(names):
                if tagged is not None:
                    logger.info(f"Tagged extraction for {ticker} FY{fiscal_year} is not usable; names extractor used.")
                return names, names_integrity
            drop_invalid_values(names)

        reasons = []
        for reading in (tagged, names):
            if reading is None:
                continue
            kept = keep_with_gaps(reading, target_years)
            if kept is None:
                reasons.append(f"{reading.extractor}: no revenue for both FY{fiscal_year - 1} and FY{fiscal_year}")
                continue
            integrity = assess_statement_integrity(kept)
            if integrity.is_usable:
                logger.info(f"{kept.extractor} extraction for {ticker} FY{fiscal_year} kept with gaps: {kept.missing_fields}.")
                return kept, integrity
            reasons.extend(f"{kept.extractor}: failed check {c['name']}" for c in integrity.failed_identity_checks
                           if c.get("critical"))
        raise ValueError(f"The statements of {ticker} FY{fiscal_year} could not be read well enough for an audit "
                         f"({'; '.join(reasons) or 'no income statement was found'}).")

    @staticmethod
    def _extract_names(
        tables: Dict[str, List[Dict[str, Any]]],
        debt_notes: List[Dict[str, Any]],
        supporting: List[Dict[str, Any]],
        ticker: str,
        fiscal_year: int,
        target_years: List[int],
        tagged: Optional[ExtractionResult] = None,
    ) -> Tuple[Optional[ExtractionResult], Optional[StatementIntegrity]]:
        """The row-names reading; `tagged` only confirms that a debt or securities line no row was found for is really none."""
        if not tables.get("income_statement"):
            return None, None
        try:
            parsed = extract_audit_inputs(
                build_statement_grids(tables), fiscal_year, target_years, debt_notes=build_note_grids(debt_notes),
                supporting_notes=build_note_grids(supporting),
            )
            parsed.settle_missing_rows(tagged)
            return parsed, assess_statement_integrity(parsed)
        except Exception as e:
            logger.warning(f"Statement extraction failed for {ticker} FY{fiscal_year}: {e}")
            return None, None

    @staticmethod
    def _extract_tagged(ticker: str, fiscal_year: int, target_years: List[int]) -> Optional[ExtractionResult]:
        """The tagged extraction, or None when the target filing has no readable tree (no iXBRL facts or links) or
        the extraction fails: a window read only from older filings is not this filing's audit."""
        try:
            result = extract_tagged(ticker, fiscal_year, target_years, layers=TAGGED_LAYERS)
        except Exception as e:
            logger.warning(f"Tagged extraction failed for {ticker} FY{fiscal_year}: {e!r}; names extractor used.")
            return None
        if not any(p.get("filing_year") == fiscal_year for p in result.field_provenance.values()):
            logger.info(f"No tagged facts for {ticker} FY{fiscal_year}; names extractor used.")
            return None
        return result

    @staticmethod
    def _load_tree(ticker: str, fiscal_year: int) -> Optional[FilingTree]:
        try:
            return load_tree(ticker, fiscal_year)
        except Exception as e:
            logger.warning(f"The tags of {ticker} FY{fiscal_year} could not be read for its one-offs and bought companies: {e!r}.")
            return None

    @staticmethod
    def _list_one_offs(
        tree: Optional[FilingTree], fiscal_year: int, extraction: ExtractionResult,
    ) -> Tuple[Dict[int, Optional[float]], Optional[List[OneOffCandidate]]]:
        """Each year's profit and the amounts that may be one-offs; no list (None) without tags or a profit to measure by."""
        profit = {year: measure_of_profit(extraction.annual.get(year, {}).get("operating_income"),
                                          extraction.annual.get(year, {}).get("pretax_income")) for year in extraction.years}
        if tree is None or not any(profit.values()):
            return profit, None
        return profit, list_candidates(tree, fiscal_year, profit)

    @staticmethod
    def _decide_one_offs(
        cited: List[NormalizationAdjustment],
        tree: Optional[FilingTree],
        fiscal_year: int,
        pool: Mapping[str, str],
        extraction: ExtractionResult,
    ) -> Tuple[List[NormalizationAdjustment], List[Dict[str, Any]]]:
        """Direction and place from the target filing; without readable tags only the printed rows are left to say."""
        printed = extraction.annual.get(fiscal_year, {}).get("operating_income") is not None
        return decide_direction_and_place(cited, tree, fiscal_year, pool, operating_income_printed=printed)

    # ------------------------------------------------------------------
    # LLM calls
    # ------------------------------------------------------------------
    def _run_judgement_llm(self, prompt: str, callbacks: Optional[List[Any]], listed: bool = False) -> str:
        """The judge: one tool-free JSON completion on corrections, one-offs and restatement notes."""
        return complete_json(
            self.judge_model, prompt, system_prompt=self.get_system_prompt(listed), max_tokens=JUDGEMENT_MAX_TOKENS,
            max_retries=LLM_MAX_RETRIES, callbacks=callbacks,
        )

    def _run_write_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        """The write step: one tool-free JSON completion writing the auditor summary over the final audit."""
        return complete_json(self.model_name, prompt, max_tokens=WRITE_MAX_TOKENS, max_retries=LLM_MAX_RETRIES,
                             callbacks=callbacks)


def audit_financial_statements(run: RunContext, upstream: Upstream) -> FinancialAuditOutput:
    """Pipeline entry: multi-year Item 8 audit anchored on the run's filing."""
    return FinancialAuditorAgent().audit(
        ticker=run.ticker,
        fiscal_year=run.fiscal_year,
        available_fiscal_years=list(run.available_fiscal_years),
        callbacks=run.callbacks,
    )


def summarize_audit(audit: Optional[FinancialAuditOutput]) -> StatusLine:
    if audit is None:
        return "Financial statement audit unavailable", None
    severe_cnt = sum(1 for f in audit.forensic_findings if f.severity in ("high", "medium"))
    return (
        f"Audited financial statements & ratios ({severe_cnt} high/medium forensic findings, "
        f"{audit.data_quality.extraction_mode} extraction)",
        None,
    )
