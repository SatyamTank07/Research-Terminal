"""Compares the Financial Auditor's extracted fields for one filing with the filing's reviewed answer key.

For every field in every group, reads the value our extraction produces from the ingested 10-K and the key's value
(the frozen eval and dev key, `answer_key.py`), and prints both with the signed difference and its band (PASS / MINOR /
MAJOR / CRITICAL, NO KEY when the filing does not report the field, UNCLEAR when the key could not settle it). Each
FAIL also says where the key value sits in the stored filing (IN TABLE / IN TEXT ONLY / NOT STORED), and every cell's
evidence (source, basis, reason) is listed. `scorecard.py` runs the same checks over every ingested filing.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.extraction.run --ticker AAPL --fiscal-year 2025 [--show-holdout-details]

A holdout company is refused unless --show-holdout-details is passed (the holdout is then no longer clean); it is then
graded against the sealed key (evals/extraction/sealed_key.py).
"""

import argparse
from typing import Optional

from evals.extraction.answer_key import key_cells
from evals.extraction.diagnose import describe, summary
from evals.extraction.filing_check import check_filing, load_filing
from evals.extraction.key_slice import KeyCell
from evals.extraction.printing import WHERE_LEGEND, print_table
from evals.extraction.sealed_key import cells_for, key_for_run
from evals.extraction.valuation_bridge.per_share_impact import Impact, per_share_impact
from evals.holdout_view import holdout_ticker_error, holdout_warning


def _evidence(cell: KeyCell) -> str:
    parts = [cell.status] + [part for part in (cell.source, cell.basis, cell.reason) if part]
    return f"  {cell.field}: {'; '.join(parts)}"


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
    parser.add_argument("--show-holdout-details", action="store_true", help="allow a holdout company (the holdout is then no longer clean)")
    args = parser.parse_args()
    error = holdout_ticker_error(args.ticker, args.show_holdout_details)
    if error:
        parser.error(error)
    warning = holdout_warning("eval", args.ticker, args.show_holdout_details)

    filing = load_filing(args.ticker.upper(), args.fiscal_year)
    sealed_key = key_for_run({filing.ticker})
    if sealed_key is not None:
        cells, key_name = cells_for(sealed_key, filing.ticker, filing.fiscal_year), "sealed key"
    else:
        cells, key_name = key_cells(filing.ticker, filing.fiscal_year), "answer key"
    if cells is None:
        raise SystemExit(f"No answer key yet for {filing.ticker} {filing.fiscal_year}: build its slice "
                         "(evals/extraction/answer_key/README.md).")
    checked = check_filing(filing, cells, key_name)

    if warning:
        print(warning)

    print(f"{filing.ticker} FY{filing.fiscal_year} (period end {filing.period_end}), in millions ($ unless marked shares)")
    print(f"Graded against the {key_name}")

    ours_values = {c.field.name: c.ours for c in checked}
    key_values = {c.field.name: c.key for c in checked}
    rows, sources, wheres, last_group = [], [], [], None
    for c in checked:
        if c.group != last_group:
            rows.append([f"[{c.group}]"])
            last_group = c.group
        band = c.result.band.value + (f" ({c.result.reason})" if c.result.reason else "")
        impact = per_share_impact(c.field.name, c.ours, c.key, ours_values, key_values)
        if c.locations:
            wheres.append(describe(c.field.name, c.locations))
        rows.append([
            c.field.name + ("" if c.field.unit == "USD" else f" ({c.field.unit})"), _musd(c.ours), _musd(c.key),
            _musd(c.result.diff_musd, signed=True), _pct(c.result.diff_pct), _impact(impact),
            summary(c.locations) if c.locations else "-", band,
        ])
        sources.append(_evidence(cells[c.field.name]))

    print()
    print_table(["field", "ours", "key", "diff", "% diff", "FV/share", "where", "band"], rows)
    print("FV/share: how much the error moves our fair value per share (+ = too high); $ for balances, % for share counts.")
    print(WHERE_LEGEND)
    if wheres:
        print()
        print("Where each FAIL breaks (the key value searched in the filing's stored chunks):")
        print("\n".join(wheres))
    print()
    print("Key evidence (status; source; basis; reason):")
    print("\n".join(sources))


if __name__ == "__main__":
    main()
