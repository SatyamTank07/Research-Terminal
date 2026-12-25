"""Layer 5, confidence: one decision-model call per filing that asks, for every picked (field, period), which printed
option is the field, and flags the picks the model doubts.

The model reads the three statements as printed plus the definitions of the fields asked, never our maths results,
statuses or reasons: it judges the pick cold. Each question lists the options (our pick, the candidates the resolver
turned down, neighbouring rows, "none of these") in statement order, so it never marks which one is ours. Our pick's
probability is read by option id; a pick is flagged when another option is on top or its probability is under the
cut-off. A call that fails, or text too large for the model, keeps every pick as it is, marked "confidence not run":
a doubt is never turned into a gap here.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from app.agents.specialized.financial_auditor.context.tagged.definitions import FIELD_DEFINITIONS
from app.agents.specialized.financial_auditor.context.tagged.options import FieldOptions, Option
from app.services.ai_gateway import ChoiceAnswer, ChoiceQuestion, DecisionError, evaluate_choices
from app.services.statement_tree import FilingTree

logger = logging.getLogger("finance_agent.auditor.confidence")

STATEMENTS: Tuple[Tuple[str, str], ...] = (
    ("income_statement", "Income statement"),
    ("balance_sheet", "Balance sheet"),
    ("cash_flow", "Cash flow statement"),
)
# The smallest candidate window is 32k tokens: about 100k characters of text and questions leaves room for the answers.
MAX_TEXT_CHARS = 100_000

BELOW_CUTOFF = "below cut-off"
OTHER_ON_TOP = "top option is another"
NO_ANSWER = "no answer"
NOT_RUN = "confidence not run"

Key = Tuple[str, str]  # (field, period)
Client = Callable[..., Dict[str, ChoiceAnswer]]


@dataclass(frozen=True)
class Confidence:
    probability: float  # of our pick; 0 when the model gave none
    top: Optional[str]  # the option id the model puts first, None when unknown
    flagged: bool
    reason: Optional[str]  # BELOW_CUTOFF | OTHER_ON_TOP | NO_ANSWER | NOT_RUN; None when not flagged
    ran: bool


def shared_text(tree: FilingTree, fields: Iterable[str]) -> str:
    """The three statements as printed (best chunk per kind), then the definitions of the fields asked."""
    parts: List[str] = []
    for kind, title in STATEMENTS:
        chunks = tree.statement_tables.get(kind) or []
        markdown = chunks[0].markdown.strip() if chunks else ""
        if markdown:
            parts.append(f"## {title}\n\n{markdown}")
    asked = [f for f in dict.fromkeys(fields) if f in FIELD_DEFINITIONS]
    if asked:
        parts.append("## Field definitions\n\n" + "\n".join(f"- {f}: {FIELD_DEFINITIONS[f]}" for f in asked))
    return "\n\n".join(parts)


def amount_text(value: float) -> str:
    return f"{value:,.0f}" if abs(value - round(value)) < 1e-6 else f"{value:,}"


def option_text(option: Option) -> str:
    if option.is_none:
        return option.labels[0]
    return f"{' / '.join(option.labels)}: {amount_text(option.value)}"


def question_id(field: str, period: str) -> str:
    return f"{field}__{period.replace('-', '_')}"


def _question(options: FieldOptions) -> ChoiceQuestion:
    definition = FIELD_DEFINITIONS.get(options.field, "")
    prompt = (f"Which printed amount is {options.field} for the fiscal year ending {options.period}? {definition} "
              "Amounts are in units (dollars or shares), not in the statement's printed scale.").strip()
    return ChoiceQuestion(question_id(options.field, options.period), prompt,
                          tuple((option.id, option_text(option)) for option in options.options))


def questions_for(options_by_field: Mapping[Key, FieldOptions]) -> List[ChoiceQuestion]:
    """One choice question per (field, period), options in the order shown to the model."""
    return [_question(options) for options in options_by_field.values()]


def text_size(text: str, questions: Sequence[ChoiceQuestion]) -> int:
    return len(text) + sum(len(q.prompt) + sum(len(t) for _, t in q.options) for q in questions)


def has_statements(tree: FilingTree) -> bool:
    return any((tree.statement_tables.get(kind) or [None])[0] and tree.statement_tables[kind][0].markdown.strip()
               for kind, _ in STATEMENTS)


def read_confidence(answer: Optional[ChoiceAnswer], ours_id: str, cutoff: float) -> Confidence:
    """Our pick's confidence from one answer, by option id; unknown ids were already dropped by the client."""
    if answer is None:
        return Confidence(0.0, None, True, NO_ANSWER, True)
    probability = answer.probabilities.get(ours_id, 0.0)
    top = answer.top
    if top is None and answer.probabilities:
        top = max(answer.probabilities, key=answer.probabilities.get)
    if top is not None and top != ours_id:
        return Confidence(probability, top, True, OTHER_ON_TOP, True)
    if probability < cutoff:
        return Confidence(probability, top, True, BELOW_CUTOFF, True)
    return Confidence(probability, top, False, None, True)


def _not_run(options_by_field: Mapping[Key, FieldOptions]) -> Dict[Key, Confidence]:
    return {key: Confidence(0.0, None, False, NOT_RUN, False) for key in options_by_field}


def score_filing(tree: FilingTree, options_by_field: Mapping[Key, FieldOptions], *, model: str, cutoff: float,
                 client: Client = evaluate_choices, cache_dir: Optional[Path] = None,
                 max_chars: int = MAX_TEXT_CHARS) -> Dict[Key, Confidence]:
    """(field, period) -> our pick's confidence, from one decision call for the whole filing."""
    if not options_by_field:
        return {}
    if not has_statements(tree):
        return _not_run(options_by_field)
    text = shared_text(tree, (options.field for options in options_by_field.values()))
    questions = questions_for(options_by_field)
    if text_size(text, questions) > max_chars:
        logger.warning("confidence not run: text too large for the model (%d chars)", text_size(text, questions))
        return _not_run(options_by_field)
    try:
        answers = client(model, text, questions, cache_dir=cache_dir)
    except DecisionError as exc:
        logger.warning("confidence not run: %s", exc)
        return _not_run(options_by_field)
    return {key: read_confidence(answers.get(question_id(options.field, options.period)), options.ours_id, cutoff)
            for key, options in options_by_field.items()}
