# Corrected answer key: plan

Part B of the extraction redesign. Part A (new holdout, sealed-key slot) is merged (#35).

## Goal

The eval grades our extraction against a key that is itself right. Today the eval and dev key is recomputed on every run
from SEC company facts through our tag recipes, and the 2026-12-09 independent read found 19 cells where those recipes
pick the wrong tag (WMT / PFE revenue, CRM / CSCO / MCD / GE D&A, AMD pretax, CVX / DE debt, CVX noncontrolling
interests, WMT SBC) plus one company mis-tag (MCD diluted shares). A wrong key gives false confidence both ways: it fails
a right extraction or passes a wrong one.

## Decisions (user, 2026-12-15)

1. Captive finance arms are consolidated: CAT capex includes equipment leased to others; CAT and DE debt include the
   financial-services borrowings.
2. Interest expense is debt interest only; finance-lease interest is left out (leases are not debt).
3. Long-term investments count as marketable securities only when the notes show they are marketable (fair-value debt
   securities or listed shares); otherwise the cell is unclear.
4. When no stock-compensation add-back is printed in operating cash flow, the stock-compensation expense (the tagged
   expense) is used, not the equity-statement line.
5. The eval and dev key is a frozen, reviewed file in git: per cell a value, a status, the source and the reason. The
   scorecard grades against it; the SEC company facts are only a report-only drift check.

Earlier decisions that carry over: revenue is the S-X 5-03 caption 1 total (WMT membership income and PFE alliance
revenue in, XOM equity-affiliate and other income out); a combined "payables and accrued liabilities" or "accounts and
notes receivable" line gives way to the trade amount the notes print; finance and operating leases are not debt.

## Tasks

### Task 1: field rules and the key format (code, tests)

- New `evals/extraction/answer_key/README.md`: how the key is built, the four statuses, and the field rules with every
  edge case above, written once for the reviewers and the sealed holdout agents.
- `fields.py` definitions (the strings printed into reports and agent inputs) brought in line with the rules.
- New `evals/extraction/answer_key.py`: one slice file per filing (`answer_key/<TICKER>_<FY>.json`), the cell check shared
  with the sealed key (same statuses: agreed, decided, unclear, not_in_filing; optional source, basis and reason), a
  loader, and "the key for this filing" lookup. `sealed_key.py` reuses the shared cell check.
- Tests: a sound slice loads; unknown field, duplicate field, value missing on agreed / decided, a ticker in the wrong
  set, and a missing field are refused naming the file and rule; the sealed key's existing tests still pass.

### Task 2: grade against the frozen key (code, tests)

- `filing_check.check_filing` grades every eval and dev filing against its slice (agreed / decided -> graded,
  unclear -> UNCLEAR, not_in_filing -> NO KEY), holdout filings against the sealed key as now. A filing with no slice
  is not graded and is listed as "no answer key yet".
- The accepted-differences list (`accepted.py`, Band ACCEPTED) is removed: the cases it covered become key values.
- `run.py` and `scorecard.py` no longer need the SEC download to grade; a new `--key-drift` report lists every cell
  where the frozen key and the SEC recipes differ, with the cell's reason (report only, never scored).
- Tests: grading reads the slice, unclear cells stay out of the score, a filing without a slice is listed and not
  graded, the drift report lists only differing cells.

### Task 3: build and review the key for the 59 eval and dev filings (data)

- Three readings per cell: the SEC recipe value, the per-cell iXBRL tag value (2026-12-09 investigation) and the
  independent read of the printed statements (2026-12-09, Sonnet, tags stripped).
- Recipe and printed read agree -> agreed. Otherwise every cell is reviewed against the printed tables: decided with
  a reason, unclear when the filing does not settle it, not_in_filing when the line is not reported. The 90 cells with
  no tag are checked against the printed row and, where possible, an accounting identity.
- One slice per filing written to `evals/extraction/answer_key/`, then a scorecard run on eval and dev and a new
  baseline. The score change is reported cell by cell (old key vs new key).

### Task 4: the sealed holdout key (agents, no repo change except the inputs tool)

- New `evals/extraction/key_inputs.py`: writes one filing's agent input (field rules, printed tables with tags stripped,
  the SEC recipe values) to a given folder; used for the holdout now and for any filing added later.
- 12 fresh agents (opus, high), at most 2 at a time, each writes `data/sealed/<TICKER>.json` following the README;
  replies are counts only; the session never opens `data/sealed/`.
- Merge, then the first holdout extraction score (aggregate only).

## Checks

- Targeted tests per task (`tests/evals`), full eval tests before the PR.
- Eval and dev scorecards after task 3; holdout aggregate after task 4.
- Memory updated after each task.
