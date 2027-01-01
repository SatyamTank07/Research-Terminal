"""Where a missed one-off was lost: before the model, in the model, or in our code after it.

The text the model was given is the one of the replayed run. Whatever cannot be proven is "unknown", never guessed.
"""

from typing import List, Optional

from app.agents.shared.figures import collect_known_figures
from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment
from evals.audits.labels import ONE_OFF, FilingLabels, OneOffLabel
from evals.audits.matches import FilingMatches, fingerprint, item_key, match_of
from evals.audits.one_offs import holds_of, reported_items
from evals.audits.play import Played

NOT_GIVEN = "(a) the proof was not in the text the model was given"
NOT_PROPOSED = "(b) the model was given the proof but did not propose it"
REJECTED = "(c) the model proposed it and our code rejected it"
UNKNOWN = "unknown"


def lost_proposals(played: Played) -> List[NormalizationAdjustment]:
    """What the model proposed and the audit does not hold."""
    held = {item_key(item) for item in reported_items(played.audit)}
    return [item for item in played.proposed if item_key(item) not in held]


def rejection(item: NormalizationAdjustment, played: Played) -> str:
    for entry in played.rejected:
        if (entry["fiscal_year"], entry["label"], entry["amount"]) == item_key(item):
            return entry["rejection"]
    return "the reason is not recorded"


def where_lost(label: OneOffLabel, filing: FilingLabels, matches: FilingMatches, played: Optional[Played]) -> str:
    if played is None:
        return f"{UNKNOWN}: the saved report does not hold what the model was given and proposed"
    if played.judge_unreadable:
        return f"{UNKNOWN}: the model's reply could not be read"
    family = {label.key, *(other.key for other in (*filing.wholes(label), *filing.parts(label)))}
    open_items = []
    for item in lost_proposals(played):
        match = match_of(item, filing, matches)
        if match is None:
            open_items.append(item.label)
        elif family & {held.key for held in holds_of(match, filing)}:
            return f"{REJECTED}: {rejection(item, played)} ('{item.label}')"
    if open_items:
        return f"{UNKNOWN}: '{open_items[0]}' was proposed, rejected and is not matched yet"
    if played.malformed_adjustments:
        return f"{UNKNOWN}: {played.malformed_adjustments} proposed one-off(s) could not be read by our code"
    for item in played.proposed:
        match = match_of(item, filing, matches)
        if match is not None and label.name in match.could_hold and match.fiscal_year == label.fiscal_year:
            return f"{UNKNOWN}: the unsure match of '{item.label}' could hold it"
    return _not_proposed(label, filing, matches, played)


def _not_proposed(label: OneOffLabel, filing: FilingLabels, matches: FilingMatches, played: Played) -> str:
    """Whether the model had been given the event itself, or a larger amount that holds nothing but one-offs."""
    mixed: List[str] = []
    unsure: List[str] = []
    for one in (label, *(whole for whole in filing.wholes(label) if whole.verdict == ONE_OFF)):
        if _printed(one, played):
            return NOT_PROPOSED + ("" if one is label else f" (only inside '{one.name}', {one.amount:,.0f})")
        for row in matches.rows:
            held = [filing.one_off(row.fiscal_year, held.label) for held in row.holds]
            if one not in held or row.row not in played.pool.get(row.chunk_id, ""):
                continue
            if any(other.verdict != ONE_OFF for other in held):
                mixed.append(row.row)
            elif row.unsure:
                unsure.append(row.row)
            else:
                return f"{NOT_PROPOSED} (only inside this row of one-offs: {row.row})"
    if unsure:
        return f"{UNKNOWN}: not proposed; the tables shown do not name it, and it is unsure whether this row holds it: {unsure[0]}"
    if matches.searched_tables != fingerprint(played.pool):
        return f"{UNKNOWN}: not proposed, and nobody has searched the tables the model was given for a row that holds it"
    where = ", ".join(dict.fromkeys(quote.item for quote in label.quotes))
    shown = f"; the tables shown only hold it mixed with other costs: {mixed[0]}" if mixed else ""
    return f"{NOT_GIVEN}: it stands in {where}, outside the tables shown{shown}"


def _printed(label: OneOffLabel, played: Played) -> bool:
    """One of the label's own proofs was shown, with its amount."""
    return any(quote.chunk_id in played.pool and any(abs(figure - label.amount) < 0.5 for figure in
               collect_known_figures(played.pool[quote.chunk_id])) for quote in label.quotes)
