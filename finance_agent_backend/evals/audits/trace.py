"""Where a missed one-off was lost: before the model, in the model, or in our code after it.

The text the model was given is the one of the replayed run. Whatever cannot be proven is "unknown", never guessed.
"""

from typing import Dict, List, Optional, Tuple

from app.agents.shared.figures import collect_known_figures
from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment
from app.agents.specialized.financial_auditor.modules.statement_integrity.verify import cites_figure
from evals.audits.labels import ONE_OFF, FilingLabels, OneOffLabel
from evals.audits.matches import FilingMatches, fingerprint, item_key, match_of
from evals.audits.one_offs import FOUND_SHARE, add_held, holds_of, reported_items, share_taken
from evals.audits.play import Played
from evals.audits.reach import where_listed

NOT_GIVEN = "(a) the proof was not in the text the model was given"
NOT_PROPOSED = "(b) the model was given the proof but did not propose it"
CALLED_NORMAL = "(b) the model was asked about it and called it a normal cost"
PARTLY_PROPOSED = "(b) the model proposed only a part of it"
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
    lost = {item_key(item) for item in lost_proposals(played)}
    family = {label.key, *(other.key for other in (*filing.wholes(label), *filing.parts(label)))}
    related: List[NormalizationAdjustment] = []  # proposed items that hold some of it, kept or rejected
    proposed: Dict[Tuple[int, str], float] = {}
    open_items = []
    for item in played.proposed:
        match = match_of(item, filing, matches)
        if match is None:
            open_items.append(item.label)
        elif family & {held.key for held in holds_of(match, filing)}:
            related.append(item)
            add_held(match, filing, proposed)
    share = share_taken(label, filing, proposed)
    rejected = [f"'{item.label}', {rejection(item, played)}" for item in related if item_key(item) in lost]
    if rejected and share >= FOUND_SHARE:  # the kept items alone hold less than that, or it would not be missed
        return f"{REJECTED}: {'; '.join(rejected)}"
    if open_items:
        return f"{UNKNOWN}: '{open_items[0]}' was proposed and is not matched yet"
    if played.malformed_adjustments:
        return f"{UNKNOWN}: {played.malformed_adjustments} proposed one-off(s) could not be read by our code"
    for item in played.proposed:
        match = match_of(item, filing, matches)
        if match is not None and label.name in match.could_hold and match.fiscal_year == label.fiscal_year:
            return f"{UNKNOWN}: the unsure match of '{item.label}' could hold it"
    if related:
        also = f"; our code rejected {'; '.join(rejected)}" if rejected else ""
        return f"{PARTLY_PROPOSED}: {', '.join(repr(item.label) for item in related)}, {share:.0%} of its amount{also}"
    return _not_proposed(label, filing, matches, played)


def _not_proposed(label: OneOffLabel, filing: FilingLabels, matches: FilingMatches, played: Played) -> str:
    """Whether the model had been asked about the event, or given it or a larger amount that holds nothing but one-offs."""
    listed = where_listed(label, filing, matches, played.candidates or ())
    if listed:
        return CALLED_NORMAL if listed == "itself" else f"{CALLED_NORMAL} ({listed})"
    if _shown(label, played):
        return NOT_PROPOSED
    parts = [part for part in filing.parts(label) if _shown(part, played)]
    if share_taken(label, filing, {part.key: part.amount for part in parts}) >= FOUND_SHARE:
        return f"{NOT_PROPOSED} (shown in its parts: {', '.join(part.name for part in parts)})"
    mixed: List[str] = []
    unsure: List[str] = []
    for one in (label, *(whole for whole in filing.wholes(label) if whole.verdict == ONE_OFF)):
        if _shown(one, played):
            return f"{NOT_PROPOSED} (the tables name only the larger item that holds it: '{one.name}', {one.amount:,.0f})"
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


def _shown(label: OneOffLabel, played: Played) -> bool:
    """The label's own quotes were shown and print its amount, or every printed amount that it is the sum of."""
    quotes = [quote for quote in label.quotes if quote.chunk_id in played.pool]
    shown = "\n".join(quote.quote for quote in quotes)
    if label.amount_calculation is None:
        return bool(quotes) and cites_figure(label.amount, shown)
    printed = "\n".join(quote.quote for quote in label.quotes)
    terms = [term for term in collect_known_figures(label.amount_calculation) if term and cites_figure(term, printed)]
    return bool(terms and quotes) and all(cites_figure(term, shown) for term in terms)
