"""Layers 5-6 for one filing: options for every pick, one confidence call, then one decision call for the flagged
picks. Gaps and "not reported" fields pass through untouched; a pick carries a `Review` saying what happened to it.

A failed confidence call keeps every pick as layers 1-4 left it (`ran=False`); a failed decision call makes the flagged
picks gaps (see `decide.py`).
"""

from dataclasses import replace
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

from app.agents.shared.llm_call import complete_once
from app.agents.specialized.financial_auditor.context.tagged.confidence import (
    NOT_RUN, Client, Confidence, score_filing,
)
from app.agents.specialized.financial_auditor.context.tagged.decide import DECISION_NOT_RUN, Llm, decide_filing
from app.agents.specialized.financial_auditor.context.tagged.options import build_options
from app.agents.specialized.financial_auditor.context.tagged.resolve import FieldResult, Review, Status
from app.config import settings
from app.services.ai_gateway import evaluate_choices
from app.services.statement_tree import FilingTree

Key = Tuple[str, str]


def _decision(before: FieldResult, after: FieldResult) -> str:
    if after.status is Status.GAP_LOW_CONFIDENCE:
        return "not run" if DECISION_NOT_RUN in after.reason else "gap"
    return "switched" if after.chosen is not before.chosen else "kept"


def _review(confidence: Confidence, decision: Optional[str]) -> Review:
    flag = confidence.reason if confidence.flagged else (NOT_RUN if not confidence.ran else None)
    return Review(confidence.probability, flag, decision, confidence.ran)


def review_filing(tree: FilingTree, results: Mapping[Key, FieldResult], *, client: Client = evaluate_choices,
                  llm: Llm = complete_once, cache_dir: Optional[Path] = None,
                  confidence_model: Optional[str] = None, cutoff: Optional[float] = None,
                  decision_model: Optional[str] = None) -> Dict[Key, FieldResult]:
    """The filing's results after confidence and decision. Models and cut-off default to the settings."""
    options = build_options(tree, results)
    confidences = score_filing(tree, options, client=client, cache_dir=cache_dir,
                               model=confidence_model or settings.EXTRACTION_CONFIDENCE_MODEL,
                               cutoff=settings.EXTRACTION_CONFIDENCE_CUTOFF if cutoff is None else cutoff)
    decided = decide_filing(tree, results, options, confidences, llm=llm,
                            model=decision_model or settings.EXTRACTION_DECISION_MODEL)
    out = dict(decided)
    for key, confidence in confidences.items():
        decision = _decision(results[key], decided[key]) if confidence.flagged else None
        out[key] = replace(decided[key], review=_review(confidence, decision))
    return out
