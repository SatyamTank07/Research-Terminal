"""Compares the Financial Auditor's extracted fields for one filing with the SEC's XBRL answer key.

For every field in every group, reads the value our extraction produces from the ingested 10-K and the
fact the company tagged in that same 10-K (the year as originally reported), and prints both with the signed
difference and its band (PASS / MINOR / MAJOR / CRITICAL, or NO KEY when the SEC has no fact under the
field's tags). Each FAIL also says where the SEC value sits in the stored filing (IN TABLE / IN TEXT ONLY /
NOT STORED). `scorecard.py` runs the same checks over every ingested filing.

The SEC files are cached under evals/.cache/sec/ after the first download; --refresh-sec downloads them again.
SEC_USER_AGENT is needed only when a file is downloaded.

Usage (inside the backend container):
    docker exec -e SEC_USER_AGENT="Your Name you@example.com" finance_agent \
        python -m evals.extraction.run --ticker AAPL --fiscal-year 2025 [--refresh-sec] [--show-holdout-details]

A holdout company is refused unless --show-holdout-details is passed (the holdout is then no longer clean); it is then
graded against the sealed key (evals/extraction/sealed_key.py), not the SEC recipes.
"""

import argparse
import os
from typing import Optional

from evals.extraction.diagnose import describe, summary
from evals.extraction.field import SecAnswer, XbrlField
from evals.extraction.filing_check import check_filing, load_filing
from evals.extraction.printing import WHERE_LEGEND, print_table
from evals.extraction.sealed_key import cells_for, key_for_run
from evals.extraction.sec_xbrl import us_gaap_facts
from evals.extraction.valuation_bridge.per_share_impact import Impact, per_share_impact
from evals.filing_cik import company_cik
from evals.holdout_view import holdout_ticker_error, holdout_warning


def _sec_facts_used(field: XbrlField, answer: Optional[SecAnswer]) -> str:
    if answer is None:
        looked_for = ", ".join(field.tags) if field.tags else "the tags its recipe reads"
        return f"  {field.name}: no SEC fact under {looked_for}"
    if not answer.terms:
        return f"  {field.name}: {answer.value:,.1f} ({answer.note})"
    terms = " ".join(
        f"{'+' if sign > 0 else '-'} {fact.tag} {fact.value:,.1f}" for sign, fact in answer.terms
    ).lstrip("+ ")
    filings = sorted({f"{fact.accession} filed {fact.filed}" for _, fact in answer.terms})
    return f"  {field.name}: {terms}  ({'; '.join(filings)})"


def _musd(value: Optional[float], signed: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value:+,.1f}" if signed else f"{value:,.1f}"


def _pct(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:+.2f}%"


def _impact(impact: Optional[Impact]) -> str:
    if impact is None:
        return "-"
    if impact.usd_per_share is not None:
        sign = "-" if impact.usd_per_share < 0 else "+"
        return f"{sign}${abs(impact.usd_per_share):,.2f}"
    return _pct(impact.pct_of_fair_value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--fiscal-year", type=int, required=True)
    parser.add_argument("--refresh-sec", action="store_true", help="download the SEC files again instead of reading the cache")
    parser.add_argument("--show-holdout-details", action="store_true", help="allow a holdout company (the holdout is then no longer clean)")
    args = parser.parse_args()
    error = holdout_ticker_error(args.ticker, args.show_holdout_details)
    if error:
        parser.error(error)
    warning = holdout_warning("eval", args.ticker, args.show_holdout_details)

    filing = load_filing(args.ticker.upper(), args.fiscal_year)
    user_agent = os.getenv("SEC_USER_AGENT")
    us_gaap, downloaded_on = us_gaap_facts(
        filing.ticker, user_agent, refresh=args.refresh_sec, company_cik=company_cik(filing.ticker, user_agent, False)
    )
    sealed_key = key_for_run({filing.ticker})
    sealed = cells_for(sealed_key, filing.ticker, filing.fiscal_year) if sealed_key is not None else None
    accession, checked = check_filing(filing, us_gaap, sealed=sealed)

    if warning:
        print(warning)

    print(f"SEC answer key downloaded {downloaded_on.isoformat()} (--refresh-sec to download again)")
    print(f"{filing.ticker} FY{filing.fiscal_year} (period end {filing.period_end}), in millions ($ unless marked shares)")
    print(f"Graded against the year's original 10-K: {accession or 'none found'}")

    ours_values = {c.field.name: c.ours for c in checked}
    sec_values = {c.field.name: c.sec for c in checked}
    rows, sources, wheres, last_group = [], [], [], None
    for c in checked:
        if c.group != last_group:
            rows.append([f"[{c.group}]"])
            last_group = c.group
        band = c.result.band.value + (f" ({c.result.reason})" if c.result.reason else "")
        impact = per_share_impact(c.field.name, c.ours, c.sec, ours_values, sec_values)
        if c.locations:
            wheres.append(describe(c.field.name, c.locations))
        rows.append([
            c.field.name + ("" if c.field.unit == "USD" else f" ({c.field.unit})"), _musd(c.ours), _musd(c.sec),
            _musd(c.result.diff_musd, signed=True), _pct(c.result.diff_pct), _impact(impact),
            summary(c.locations) if c.locations else "-", band,
        ])
        sources.append(_sec_facts_used(c.field, c.answer))

    print()
    print_table(["field", "ours", "SEC", "diff", "% diff", "FV/share", "where", "band"], rows)
    print("FV/share: how much the error moves our fair value per share (+ = too high); $ for balances, % for share counts.")
    print(WHERE_LEGEND)
    if wheres:
        print()
        print("Where each FAIL breaks (the SEC value searched in the filing's stored chunks):")
        print("\n".join(wheres))
    print()
    print("SEC facts used:")
    print("\n".join(sources))


if __name__ == "__main__":
    main()
