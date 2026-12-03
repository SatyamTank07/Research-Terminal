"""Step 15: is each stored 10-K the SEC filing it claims to be, with the right period end and fiscal year?

Three checks per stored filing, against the SEC filing index:
  sec_10k     its file name is an original 10-K in the index (not missing, not a 10-K/A amendment);
  period_end  its stored period end equals the SEC's report date for that filing;
  fiscal_year its stored fiscal year is the year the period ends in. A 52/53-week year that ends in the first days
              of January belongs to the year before (it ran almost entirely in that year).

The fiscal year is checked against the period end, not the filer's own tag (dei:DocumentFiscalYearFocus, which
ingestion reads): a filer can tag the wrong year, and then two different 10-Ks claim the same fiscal year.
"""

from datetime import date
from typing import List, Optional, Sequence, Tuple

from evals.ingestion.check import CheckResult
from evals.ingestion.sec_index import IndexedFiling
from evals.ingestion.stored import StoredFiling

# A fiscal year ending on or before this day of January is the previous year's (52/53-week calendars).
EARLY_JANUARY_LAST_DAY = 7


def expected_fiscal_year(period_end: str) -> int:
    end = date.fromisoformat(period_end)
    if end.month == 1 and end.day <= EARLY_JANUARY_LAST_DAY:
        return end.year - 1
    return end.year


def find_in_index(stored: StoredFiling, index: Sequence[IndexedFiling]) -> Optional[IndexedFiling]:
    """The index entry with the stored file's name; an original 10-K wins over an amendment of the same file."""
    matches = [f for f in index if f.document.lower() == stored.source_filename.lower()]
    return next((f for f in matches if f.form == "10-K"), matches[0] if matches else None)


def check_filing_dates(stored: StoredFiling, index: Sequence[IndexedFiling]) -> Tuple[Optional[IndexedFiling], List[CheckResult]]:
    """The SEC filing the stored document is, and the three step-15 checks on it."""
    sec = find_in_index(stored, index)
    if sec is None:
        sec_10k = CheckResult("sec_10k", False, f"{stored.source_filename} is not in the SEC's 10-K index")
    elif sec.form != "10-K":
        sec_10k = CheckResult("sec_10k", False, f"{stored.source_filename} is a {sec.form} ({sec.accession}), not an original 10-K")
    else:
        sec_10k = CheckResult("sec_10k", True, f"{sec.accession} filed {sec.filed}")

    if sec is None:
        period_end = CheckResult("period_end", False, f"stored {stored.period_end}, no SEC filing to compare with")
    elif stored.period_end != sec.period_end:
        period_end = CheckResult("period_end", False, f"stored {stored.period_end} vs SEC {sec.period_end}")
    else:
        period_end = CheckResult("period_end", True, sec.period_end)

    # The SEC's date when the filing is found, else the stored one: the year rule needs only a date.
    reference_end = sec.period_end if sec is not None else stored.period_end
    if not reference_end:
        fiscal_year = CheckResult("fiscal_year", False, f"stored FY{stored.fiscal_year}, no period end to check it against")
    else:
        expected = expected_fiscal_year(reference_end)
        fiscal_year = CheckResult(
            "fiscal_year",
            stored.fiscal_year == expected,
            f"stored FY{stored.fiscal_year}, period ending {reference_end} is FY{expected}",
        )
    return sec, [sec_10k, period_end, fiscal_year]
