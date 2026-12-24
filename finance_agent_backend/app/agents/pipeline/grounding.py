"""What a finished run's checks removed, in one shape for every agent, so runs can be compared and added up.

`evidence` covers the agents whose claims need filing quotes, `prose` the writers whose figures need fact slots. An
agent that did not run, or whose model wrote nothing, has no entry: "not counted" is never shown as zero.
"""

from typing import Any, Dict, Mapping, Optional

from pydantic import BaseModel, Field

from app.agents.shared.prose_counts import ProseCounts

PROSE_WRITERS = {"financial_audit": "auditor", "forecast": "forecast", "dcf_valuation": "valuation"}


class EvidenceCounts(BaseModel):
    """Claims an agent's model proposed and the filing quotes it gave for them."""

    claims: int = 0
    claims_dropped: int = 0
    quotes_verified: int = 0
    quotes_not_in_filing: int = 0
    quotes_off_topic: int = Field(0, description="Real filing text that does not evidence the claim")

    @property
    def quotes(self) -> int:
        return self.quotes_verified + self.quotes_not_in_filing + self.quotes_off_topic


class RunGrounding(BaseModel):
    evidence: Dict[str, EvidenceCounts] = Field(default_factory=dict)
    prose: Dict[str, ProseCounts] = Field(default_factory=dict)
    citations: Optional[int] = Field(None, description="Numbered sources the report shows")
    dead_citations: Optional[int] = Field(None, description="Sources whose filing text no longer exists; None when not built")


def count_grounding(outputs: Mapping[str, Any], report: Any) -> RunGrounding:
    """The counts of every agent that ran, and of the report's own prose and sources."""
    evidence: Dict[str, EvidenceCounts] = {}
    moat, risk = outputs.get("business_moat"), outputs.get("risk_audit")
    if moat is not None and moat.data_quality.claims_proposed:
        dq = moat.data_quality
        evidence["strategist"] = EvidenceCounts(
            claims=dq.claims_proposed, claims_dropped=dq.claims_dropped, quotes_verified=dq.quotes_verified,
            quotes_not_in_filing=dq.quotes_rejected, quotes_off_topic=dq.quotes_off_topic,
        )
    if risk is not None and risk.data_quality.risks_proposed:
        dq = risk.data_quality
        evidence["risk"] = EvidenceCounts(
            claims=dq.risks_proposed, claims_dropped=dq.risks_dropped_unverified, quotes_verified=dq.quotes_verified,
            quotes_not_in_filing=dq.quotes_rejected,
        )
    written = {name: outputs[key].prose_counts for key, name in PROSE_WRITERS.items() if outputs.get(key) is not None}
    written["synthesizer"] = report.prose_counts
    return RunGrounding(
        evidence=evidence, prose={name: counts for name, counts in written.items() if counts is not None},
        citations=len(report.sources), dead_citations=report.dead_citations,
    )


__all__ = ["EvidenceCounts", "RunGrounding", "count_grounding"]
