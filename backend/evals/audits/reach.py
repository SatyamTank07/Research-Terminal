"""How many labelled one-offs are on the list of amounts that the Financial Auditor looks at, before any model chooses.

Free: reads the stored filings only. An event counts as listed when the list holds its amount in its year, or the
larger amount that holds it: a whole of the answer key, or a row that a reader matched to it. Being listed is not being found: the model still has to say that it is a one-off.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.audits.reach
"""

import argparse
from typing import List, Sequence

from app.agents.specialized.financial_auditor.modules.earnings_normalization import (
    OneOffCandidate,
    list_candidates,
    measure_of_profit,
)
from app.services.statement_tree import load_tree
from evals.audits.labels import ONE_OFF, FilingLabels, OneOffLabel, load_labels
from evals.audits.matches import SAME_AMOUNT, FilingMatches, load_matches, same


def where_listed(label: OneOffLabel, filing: FilingLabels, matches: FilingMatches, candidates: Sequence[OneOffCandidate]) -> str:
    """"itself", the name of the larger amount, or nothing."""
    def on_the_list(amount: float) -> bool:
        return any(same(amount, found.amount, SAME_AMOUNT)
                   for one in candidates for year, found in one.years.items() if year == label.fiscal_year)

    if on_the_list(label.amount):
        return "itself"
    for whole in filing.wholes(label):
        if on_the_list(whole.amount):
            return f"in '{whole.name}', {whole.amount:,.0f}"
    for holder, name in [*((row, row.row) for row in matches.rows), *((item, item.item) for item in matches.items.values())]:
        if holder.fiscal_year == label.fiscal_year and not holder.unsure and label.name in {held.label for held in holder.holds} \
                and on_the_list(holder.amount):
            return f"in '{name}', {holder.amount:,.0f}"
    return ""


def listed(filing: FilingLabels) -> List[OneOffCandidate]:
    profit = {base.fiscal_year: measure_of_profit(None if base.operating_income_derived else base.operating_income, base.pretax_income)
              for base in filing.base}
    return list_candidates(load_tree(filing.ticker, filing.fiscal_year), filing.fiscal_year, profit)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", action="store_true", help="print the whole list")
    args = parser.parse_args()
    reached = total = 0
    filings = load_labels()
    matches = load_matches(filings)
    for filing in filings:
        if not filing.one_offs:
            continue
        candidates = listed(filing)
        wanted = [label for label in filing.one_offs if label.verdict == ONE_OFF and not label.small]
        where = {label.key: where_listed(label, filing, matches[filing.name], candidates) for label in wanted}
        found = [label for label in wanted if where[label.key]]
        reached, total = reached + len(found), total + len(wanted)
        print(f"\n== {filing.name} == {len(candidates)} rows, {len(found)} of {len(wanted)} large one-offs listed")
        for label in wanted:
            print(f"  {'listed ' if label in found else 'MISSING'} FY{label.fiscal_year} {label.name}, {label.amount:,.0f} {where[label.key]}".rstrip())
        for one in candidates if args.rows else ():
            amounts = ", ".join(f"FY{year} {found.amount:,.0f}" for year, found in one.years.items())
            print(f"    {one.id}{f' (in {one.part_of})' if one.part_of else ''} {one.label} [{one.kind}]: {amounts}")
    print(f"\n{reached} of {total} large one-offs are on the list")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
