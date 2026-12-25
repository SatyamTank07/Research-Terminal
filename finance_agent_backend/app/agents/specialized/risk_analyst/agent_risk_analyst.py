"""Risk & Red Flag Analyst Agent (evidence-first).

Code reads the complete Item 1A of the target 10-K (and the prior-year Item 1A for a disclosure diff), or searches the
filing once per risk vector when Item 1A cannot be located, and reads the pending legal matters (Item 3 or the legal
note) before the LLM runs. One tool-free judge call proposes a ranked risk inventory with verbatim quotes and
likelihood / impact ratings; code then verifies every quote against the gathered chunks, drops unsupported claims,
applies materiality and boilerplate screens, merges duplicates, derives severity from a fixed likelihood x impact
matrix, re-points the primary threat when needed, and renders the verified risk matrix and evidence table. A focused
repair call proposes risks for material figures the inventory left uncited.
"""

import logging
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from app.agents.pipeline.contract import RunContext, StatusLine, Upstream
from app.agents.shared.filing.sections import build_section_context
from app.agents.shared.llm_call import UnreadableReply, complete_json, parse_json_content
from app.agents.shared.prompts import render_prompt
from app.agents.specialized.risk_analyst.assemble import Pool, assemble_not_provided, assemble_risk_audit
from app.agents.specialized.risk_analyst.context import (
    RISK_SECTION_ITEM,
    coverage_notes,
    locate_item1a,
    locate_legal_proceedings,
    resolve_prior_year,
    retrieve_risk_passages,
    section_not_provided,
)
from app.agents.specialized.risk_analyst.modules.disclosure_changes import (
    RiskDisclosureDiff,
    SentenceIndex,
    build_prior_index,
    classify_disclosure_change,
    diff_risk_disclosures,
)
from app.agents.specialized.risk_analyst.modules.quantified_exposures import (
    QuantifiedCoverage,
    QuantifiedDisclosure,
    check_quantified_coverage,
    extract_quantified_disclosures,
    repair_targets,
)
from app.agents.specialized.risk_analyst.modules.risk_inventory import read_risk_proposals, sanitize_risk, verify_inventory
from app.agents.specialized.risk_analyst.modules.risk_profile import rank_risks, resolve_primary_threat
from app.agents.specialized.risk_analyst.state_risk_analyst import (
    RiskAuditOutput,
    RiskDataQuality,
    RiskItem,
)
from app.services.ai_gateway import DEFAULT_CHAT_MODEL

logger = logging.getLogger("finance_agent.agents.risk_analyst")

LLM_MAX_RETRIES = 5
JUDGEMENT_MAX_TOKENS = 4_000  # twice the longest reply seen in real reports (1,917 tokens)
REPAIR_MAX_TOKENS = 4_000
LLM_OUTPUT_MISSING_NOTE = "llm_output_missing: the model returned no parsable risk inventory."
NO_RISK_TEXT_NOTE = "No Item 1A text or retrieved risk passages were found, so the judge was not called."


@dataclass
class GatheredEvidence:
    """What code read before the judge: the chunks a quote may cite, the data-quality record so far, the figure
    checklist and the prior-year comparison."""

    pool: Pool
    data_quality: RiskDataQuality
    quantified: List[QuantifiedDisclosure]
    prior_index: Optional[SentenceIndex]
    diff: Optional[RiskDisclosureDiff]


class RiskAnalystAgent:
    """Evidence-first qualitative agent analyzing Item 1A risk disclosures and existential threats."""

    def __init__(self, model_name: str = DEFAULT_CHAT_MODEL):
        self.model_name = model_name

    def get_system_prompt(self) -> str:
        return render_prompt("risk_analyst", "prompt_risk_analyst.j2")

    def analyze(
        self,
        ticker: str,
        fiscal_year: int,
        available_fiscal_years: Optional[List[int]] = None,
        callbacks: Optional[List[Any]] = None,
    ) -> RiskAuditOutput:
        """Analyzes the 10-K Item 1A for `ticker` / `fiscal_year` and returns a verified RiskAuditOutput."""
        ticker = ticker.upper()
        current, located_by = locate_item1a(ticker, fiscal_year)
        if located_by != "not_found" and section_not_provided(current):
            logger.info(f"RiskAnalyst {ticker} FY{fiscal_year}: Item 1A not provided; LLM skipped")
            return assemble_not_provided(ticker, fiscal_year, current, located_by)

        prior_year = resolve_prior_year(fiscal_year, available_fiscal_years)
        prior = locate_item1a(ticker, prior_year)[0] if prior_year else []
        if prior and section_not_provided(prior):
            prior = []

        retrieved = [] if current else retrieve_risk_passages(ticker, fiscal_year)
        context, mode, chars = build_section_context(current or retrieved)
        if not current:
            mode = "rag_fallback"

        diff = None
        if current and prior:
            try:
                diff = diff_risk_disclosures(current, prior, prior_year)
            except Exception as e:
                logger.warning(f"Item 1A diff failed for {ticker} FY{fiscal_year} vs FY{prior_year}: {e}")

        quantified = extract_quantified_disclosures(current)
        legal = locate_legal_proceedings(ticker, fiscal_year)
        data_quality = RiskDataQuality(
            coverage_mode=mode,
            section_located_by=located_by,
            item1a_chunks=len(current),
            chars_read=chars,
            prior_fiscal_year=prior_year if diff else None,
            quantified_disclosures=len(quantified),
            legal_source=legal.source,
            legal_chunks=len(legal.chunks),
        )
        data_quality.notes.extend(
            coverage_notes(ticker, fiscal_year, mode, located_by, prior_year, diff is not None, legal.source)
        )

        pool: Pool = {}
        for chunk in [*current, *retrieved, *legal.chunks]:
            pool.setdefault(chunk.chunk_id, chunk.model_dump())
        evidence = GatheredEvidence(pool, data_quality, quantified, build_prior_index(prior) if diff else None, diff)
        logger.info(
            f"RiskAnalyst {ticker} FY{fiscal_year}: mode={mode}, chunks={len(current or retrieved)}, chars={chars}, "
            f"prior={prior_year if diff else None}, legal={legal.source} ({len(legal.chunks)} chunks)"
        )
        if not context:
            data_quality.notes.append(NO_RISK_TEXT_NOTE)
            return audit_proposal(evidence, RiskAuditOutput(ticker=ticker, fiscal_year=fiscal_year))[0]

        query = render_prompt(
            "risk_analyst", "prompt_risk_analyst_query.j2",
            ticker=ticker,
            fiscal_year=fiscal_year,
            coverage_mode=mode,
            section_context=context,
            diff=diff,
            quantified=quantified,
            legal=legal,
        )
        try:
            raw = parse_json_content(self._run_judgement_llm(query, callbacks))
        except UnreadableReply as e:  # the inventory stays empty and says so (LLM_OUTPUT_MISSING_NOTE)
            logger.warning(f"RiskAnalyst {ticker} FY{fiscal_year}: {e}")
            raw = {}
        proposals = read_risk_proposals(raw)
        data_quality.risks_proposed = proposals.proposed
        if proposals.malformed:
            data_quality.notes.append(f"{proposals.malformed} malformed risk entries discarded (missing title or summary).")
        if proposals.missing:
            data_quality.notes.append(LLM_OUTPUT_MISSING_NOTE)
        proposal = RiskAuditOutput(
            ticker=ticker,
            fiscal_year=fiscal_year,
            identified_risks=proposals.risks,
            primary_threat_risk_id=proposals.primary_threat_risk_id,
            primary_existential_threat=proposals.primary_existential_threat,
        )
        output, coverage = audit_proposal(evidence, proposal)
        return self._repair_coverage(output, proposal, coverage, evidence, ticker, fiscal_year, callbacks)

    def _repair_coverage(
        self,
        output: RiskAuditOutput,
        proposal: RiskAuditOutput,
        coverage: QuantifiedCoverage,
        evidence: GatheredEvidence,
        ticker: str,
        fiscal_year: int,
        callbacks: Optional[List[Any]],
    ) -> RiskAuditOutput:
        """Asks the model, in a small focused call, for risks covering material checklist figures it left uncited.

        The proposed risks are added to the model's original proposals and the whole inventory is
        re-audited, so repaired risks pass exactly the same verification, screens and ranking.
        """
        targets = repair_targets(coverage.uncovered)
        if not targets:
            return output

        pool = evidence.pool
        chunk_ids = list(dict.fromkeys(d.chunk_id for d in targets))
        prompt = render_prompt(
            "risk_analyst", "prompt_risk_analyst_repair.j2",
            ticker=ticker,
            fiscal_year=fiscal_year,
            targets=targets,
            chunks=[pool[cid] for cid in chunk_ids if cid in pool],
            existing_titles=[r.risk_title for r in output.identified_risks],
        )
        try:
            raw = parse_json_content(self._run_repair_llm(prompt, callbacks))
        except Exception as e:
            logger.warning(f"Coverage repair pass failed for {ticker} FY{fiscal_year}: {e}")
            output.data_quality.notes.append("Coverage repair pass failed; uncited quantified disclosures remain.")
            return output

        proposals = raw.get("identified_risks") if isinstance(raw.get("identified_risks"), list) else []
        repaired = []
        for idx, item in enumerate(proposals):
            sanitized = sanitize_risk(item, idx)
            if sanitized:
                sanitized["risk_id"] = f"C{idx + 1}"
                repaired.append(RiskItem.model_validate(sanitized))
        if not repaired:
            output.data_quality.notes.append("Coverage repair pass proposed no usable risks; uncited quantified disclosures remain.")
            return output

        combined = proposal.model_copy(deep=True)
        combined.identified_risks = list(combined.identified_risks) + repaired
        evidence.data_quality.risks_proposed += len(proposals)
        evidence.data_quality.notes.append(
            f"Coverage repair pass proposed {len(repaired)} risk(s) for {len(targets)} uncited quantified disclosure(s)."
        )
        return audit_proposal(evidence, combined)[0]

    def _run_judgement_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        """The judge: one tool-free JSON completion proposing the risk inventory."""
        return complete_json(
            self.model_name, prompt, system_prompt=self.get_system_prompt(), max_tokens=JUDGEMENT_MAX_TOKENS,
            max_retries=LLM_MAX_RETRIES, callbacks=callbacks,
        )

    def _run_repair_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        """Single tool-free completion for the coverage repair pass."""
        return complete_json(self.model_name, prompt, max_tokens=REPAIR_MAX_TOKENS, max_retries=LLM_MAX_RETRIES,
                             callbacks=callbacks)


def audit_proposal(evidence: GatheredEvidence, proposal: RiskAuditOutput) -> Tuple[RiskAuditOutput, QuantifiedCoverage]:
    """Runs the checklist on a copy of the proposal and of the data-quality record, so the repair pass can re-audit
    the original proposals with its risks added."""
    return build_risk_audit(
        proposal.model_copy(deep=True), evidence.pool, evidence.data_quality.model_copy(deep=True),
        evidence.quantified, evidence.prior_index, evidence.diff,
    )


def build_risk_audit(
    output: RiskAuditOutput,
    pool: Pool,
    dq: RiskDataQuality,
    quantified: List[QuantifiedDisclosure],
    prior_index: Optional[SentenceIndex],
    diff: Optional[RiskDisclosureDiff],
) -> Tuple[RiskAuditOutput, QuantifiedCoverage]:
    """Verifies the judge's risk inventory module by module and assembles the output; also returns the coverage
    check, whose uncited figures drive the repair pass.

    Inventory, then profile (rank, cap, renumber), then the year-over-year label on each kept risk, then the
    quantified coverage of the kept quotes, then the primary threat: each step reads only earlier results, and this
    order keeps the data-quality notes in the order the report has always shown them.
    """
    risks = [r.model_copy(deep=True) for r in output.identified_risks]
    if not dq.risks_proposed:
        dq.risks_proposed = len(risks)
    chosen = {r.risk_id: r for r in risks}.get(output.primary_threat_risk_id or "")

    inventory = verify_inventory(risks, pool)
    profile = rank_risks(inventory.survivors)
    for risk in profile.risks:
        risk.disclosure_change = classify_disclosure_change(
            [e.quote for e in risk.evidence if e.item == RISK_SECTION_ITEM], prior_index
        )
    quotes = [e.quote for r in profile.risks for e in r.evidence]
    quotes += [r.mitigation_evidence.quote for r in profile.risks if r.mitigation_evidence]
    coverage = check_quantified_coverage(quantified, quotes)
    threat = resolve_primary_threat(
        profile.risks, chosen, inventory.absorbed, output.primary_threat_risk_id, output.primary_existential_threat
    )
    return assemble_risk_audit(output, inventory, profile, coverage, threat, pool, diff, dq), coverage


def analyze_risks(run: RunContext, upstream: Upstream) -> RiskAuditOutput:
    """Pipeline entry: verified Item 1A risk inventory with the prior-year comparison."""
    return RiskAnalystAgent().analyze(
        ticker=run.ticker,
        fiscal_year=run.fiscal_year,
        available_fiscal_years=list(run.available_fiscal_years),
        callbacks=run.callbacks,
    )


def summarize_risks(risk: Optional[RiskAuditOutput]) -> StatusLine:
    """SSE status line summarizing the verified risk inventory."""
    if risk is None:
        return "Analyzed Item 1A risks & threats (no risk output)", None
    if risk.data_quality.coverage_mode == "not_provided":
        return "Analyzed Item 1A risks & threats (filing provides no risk factors; nothing rated)", None
    severe = sum(1 for r in risk.identified_risks if r.severity == "Severe")
    coverage = risk.data_quality.coverage_mode.replace("_", "-")
    if risk.data_quality.section_located_by == "heading_boundary":
        coverage += " (located by headings)"
    if risk.disclosure_changes:
        new_cnt = sum(1 for r in risk.identified_risks if r.disclosure_change in ("New", "Expanded"))
        change = f"{new_cnt} new/expanded vs FY{risk.disclosure_changes.prior_fiscal_year}"
    else:
        change = "no prior-year baseline"
    return (
        f"Analyzed Item 1A risks & threats ({len(risk.identified_risks)} verified risks, {severe} severe; "
        f"{coverage} read; {change})",
        None,
    )
