# New Unseen Holdout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Per the user's rule, this plan describes changes, files and tests in words only; it contains no code.

**Goal:** Draw 12 companies nobody has looked at, ingest their latest 10-K without looking at them, and build the path that will later grade them against a sealed answer key.

**Architecture:** A seeded draw from a pinned S&P 500 snapshot replaces `HOLDOUT`; the old holdout joins `DEV_SET`. One shared module decides what a holdout run may print, used by both scorecards and the single-filing `run.py`. A new sealed-key module merges the per-filing slices the sealed agents will write (part B) and hands their answers to the extraction grader. An UNCLEAR cell is left out of the score and counted, the way NO KEY is today.

**Tech Stack:** Python 3.11, `requests` + `bs4` (already in the container) for the one-off snapshot fetch, the standard library `random.Random` for the seeded draw, pytest (unittest-style classes), Docker container `finance_agent`.

**Spec:** `docs/superpowers/specs/2026-12-13-new-holdout-design.md`

## Global Constraints

- Seed: `20261213`.
- Sectors drawn: the 9 GICS sectors other than Financials and Real Estate, 1 company each, plus 3 from the leftover pool. Total 12.
- Captive-finance exclusions: F, GM, PCAR. Each one carries a written reason.
- The holdout is the latest 10-K of each company: `--years 1`.
- A holdout run prints aggregates only. `--show-holdout-details` is the only way to see details, and it prints a warning that the holdout is no longer clean.
- `data/sealed/` is gitignored and never opened by the session. Sealed agents reply with counts only.
- Commits are small and reviewed by the user before each one is made (stage first, then ask). The three commits are the three in the spec.
- Tests are hermetic: no SEC, Wikipedia or gateway calls. The suite's socket guard enforces this.
- Plans describe code in words only. Commit messages and names describe the change only, with no plan labels.

## Review Focus

1. **The extraction scorecard's "By company" lines still print on a holdout run.** Today a hidden run prints a per-company score. The spec says aggregate only, and the ingestion side will print no per-filing line. *Ask the user* in Task 3 whether a hidden run keeps the per-company line (an aggregate per company) or drops it. Test whichever answer is given.
2. **A holdout company passed to `run.py` prints every detail.** Task 3 adds the same refusal the scorecard has, and tests it.
3. **A holdout filing with no entry in the sealed key.** Example: a newer 10-K was ingested after the key was built. The scorecard must stop and say which ticker and year has no sealed answers. It must never fall back to the SEC recipe key silently. Test in Task 3.
4. **A malformed or partial slice from a sealed agent** (a missing field, an unknown status, a value missing on an agreed cell, a ticker outside `HOLDOUT`). The merge refuses with a message naming only the slice file and the rule broken, never a value. Test in Task 3.
5. **Tests that hard-code an old holdout ticker.** For example, `test_scorecard_scope.py` uses COST, which becomes a dev company. Those tests must read the holdout from `HOLDOUT` and stop naming a ticker. Fix and test in Task 1.

---

### Task 1: Snapshot, seeded draw and the new company sets (commit 1)

**Files:**
- Create: `finance_agent_backend/evals/holdout_draw.py`. It owns the snapshot fetch, the eligibility filters, the seeded draw and a small command-line entry point.
- Create: `finance_agent_backend/evals/sp500_snapshot_2026-12-13.json`. This is the pinned snapshot, written once by the fetch command.
- Modify: `finance_agent_backend/evals/ingest_eval_set.py`. COST, NKE, CSCO, VZ, UNP and MCD move into `DEV_SET`, with their existing descriptions; the `DEV_SET` comment says it now holds both former holdouts, seen and never in a baseline. `HOLDOUT` gets the 12 drawn tickers and its comment says they were drawn by `evals/holdout_draw.py` with the seed.
- Modify: `finance_agent_backend/tests/evals/extraction/test_scorecard_scope.py`. The holdout company is taken from `HOLDOUT`, not hard-coded as COST; the dev company stays GE.
- Create: `finance_agent_backend/tests/evals/test_holdout_draw.py`.
- Create: `finance_agent_backend/tests/evals/test_company_sets.py`.

**Interfaces:**
- Produces, in `evals/holdout_draw.py`:
  - `SEED`, the integer 20261213.
  - `EXCLUDED_SECTORS`, holding "Financials" and "Real Estate".
  - `CAPTIVE_FINANCE`, a mapping from each excluded ticker to its reason.
  - `SNAPSHOT_PATH`, the path to the pinned JSON file.
  - A frozen dataclass `Listed` with `ticker`, `name`, `sector` and `cik` (an integer).
  - A frozen dataclass `Drawn` with `listed` (a `Listed`), `slot` (the sector name, or "extra") and `skipped`, a tuple of the tickers passed over for having no 10-K.
  - `load_snapshot(path)`, which returns the list of `Listed`.
  - `eligible(companies, used_tickers)`, which returns a list of `Listed` after the 4 filters.
  - `draw(companies, seed, has_10k)`, which returns a list of 12 `Drawn` in sector order, then the extras. `has_10k` takes a ticker and returns a boolean.
- The snapshot JSON holds `source` (the Wikipedia "List of S&P 500 companies" URL), `fetched_on` (an ISO date) and `companies`, a list of objects with ticker, name, sector and cik.

- [ ] **Step 1: Write the failing draw tests** in `tests/evals/test_holdout_draw.py`. Each test builds a small fake company list in the test; no snapshot file and no network are involved.
  - A company in Financials or Real Estate is never eligible.
  - A ticker in the used set (given the way the eval and dev sets will be passed) is never eligible.
  - Two tickers with the same CIK (GOOG and GOOGL style) leave exactly one: the alphabetically first ticker.
  - Each `CAPTIVE_FINANCE` ticker is dropped, and every entry has a non-empty reason.
  - With a fake list of 9 sectors × 3 companies, a draw returns 12 companies: exactly one per sector with that sector as `slot`, then 3 with slot "extra". No ticker appears twice, and none of the extras repeats a sector pick.
  - Two draws with the same seed and the same list give the same 12 tickers in the same order. A different seed gives a different list. Use a fake list big enough that this holds.
  - When `has_10k` says no for a sector's first shuffled ticker, the next one in that sector's order is taken, and the skipped ticker is listed in `skipped`. A skipped company is never drawn as an extra either.
  - A sector whose every company lacks a 10-K makes the draw raise an error naming the sector. It never returns fewer than 12 quietly.
  - The order is fixed, and the test pins it: sectors are taken alphabetically, each sector's tickers are sorted before one shared seeded shuffle, and the leftover pool is sorted before its shuffle.

- [ ] **Step 2: Run them and see them fail**, with `docker exec finance_agent pytest tests/evals/test_holdout_draw.py -v`. Expected: an import error, because the module does not exist yet.

- [ ] **Step 3: Implement `evals/holdout_draw.py`.**
  - `load_snapshot` reads the JSON.
  - `eligible` applies the filters in the spec's order: sectors, used tickers, one ticker per CIK, captive finance.
  - `draw` makes one `random.Random(SEED)`. For each sector in alphabetical order, it shuffles that sector's sorted tickers and walks them until `has_10k` is true. Then it shuffles the sorted leftover pool, without the picks and without the skipped tickers, and takes the first 3 that have a 10-K.
  - The command-line entry, `python -m evals.holdout_draw`, has two modes:
    - `--fetch-snapshot` downloads the Wikipedia constituents table with `requests` and `bs4` (columns Symbol, Security, GICS Sector, CIK) and writes the dated JSON.
    - The default mode loads the pinned snapshot, builds the used set from `EVAL_SET` and `DEV_SET` (with the old holdout already moved in), and checks `has_10k` using `latest_10ks(ticker, user_agent, 1)` from `evals/ingest_eval_set.py` (true when the list is non-empty; it needs `SEC_USER_AGENT`). It prints one line per pick: slot, ticker, name, and any skipped tickers.
  - Nothing else is printed: no filing content and no figures.

- [ ] **Step 4: Run the draw tests and see them pass**, with the same command.

- [ ] **Step 5: Write the failing company-set tests** in `tests/evals/test_company_sets.py`:
  - `EVAL_SET`, `DEV_SET` and `HOLDOUT` share no ticker.
  - `HOLDOUT` has exactly 12 tickers.
  - `DEV_SET` contains COST, NKE, CSCO, VZ, UNP and MCD.
  - No `HOLDOUT` ticker is in `CAPTIVE_FINANCE`.
  - `scope_tickers("holdout")` from `evals/ingestion/sample.py` equals the `HOLDOUT` keys.

  Then change `test_scorecard_scope.py` so its holdout company is the first key of `HOLDOUT`. Run both files; the set tests fail.

- [ ] **Step 6: Fetch the snapshot and run the draw.** These are the only network steps in this task:
  - `docker exec finance_agent python -m evals.holdout_draw --fetch-snapshot` writes the snapshot. Check that it lists about 500 companies across 11 sectors, then commit it as data.
  - Move the old holdout into `DEV_SET` first, so the used set is right.
  - Run `docker exec -e SEC_USER_AGENT="..." finance_agent python -m evals.holdout_draw` and read only the 12 printed lines.

- [ ] **Step 7: Write the 12 drawn tickers into `HOLDOUT`.**
  - Each gets a one-line description of the business written from general knowledge (sector, what it sells, and any known fiscal-year quirk), never from its filing.
  - The comment names the seed and the snapshot date.

- [ ] **Step 8: Run the set tests, the draw tests, the scope tests and the whole `tests/evals` folder.** Expected: all pass.

- [ ] **Step 9: Stage and ask for review.** Stage `evals/holdout_draw.py`, the snapshot, `evals/ingest_eval_set.py` and the three test files, then ask the user to review. After their OK, commit with the message "feat(evals): draw a new 12-company holdout from a pinned S&P 500 snapshot with a fixed seed; the old holdout joins the dev set".

---

### Task 2: One rule for what a holdout run may print, used by the ingestion scorecard too (commit 2)

**Files:**
- Create: `finance_agent_backend/evals/holdout_view.py`. It holds the holdout visibility rule both scorecards share.
- Modify: `finance_agent_backend/evals/extraction/scorecard.py`. The local holdout functions and messages are removed and imported from `evals/holdout_view.py`; nothing else in its behaviour changes.
- Modify: `finance_agent_backend/evals/ingestion/scorecard.py`. It gains `--show-holdout-details`, refuses a `--ticker` on a holdout company without that flag, prints the warning when the flag is used, and in a hidden run prints only the aggregates.
- Modify: `finance_agent_backend/tests/evals/extraction/test_scorecard_scope.py`. Its imports point to `evals/holdout_view.py`.
- Create: `finance_agent_backend/tests/evals/ingestion/test_scorecard_holdout.py`.

**Interfaces:**
- Produces, in `evals/holdout_view.py`, the functions that now live in the extraction scorecard, moved without changing their behaviour:
  - `HOLDOUT_HIDDEN` and `HOLDOUT_UNCLEAN`, the two messages;
  - `covers_holdout(scope, ticker)`;
  - `hides_details(scope, ticker, show_holdout_details)`;
  - `holdout_ticker_error(ticker, show_holdout_details)`;
  - `holdout_warning(scope, ticker, show_holdout_details)`.
- Produces, in `evals/ingestion/scorecard.py`: a function `print_report(runs, hidden)` holding today's printing.
  - When `hidden` is false, it prints exactly what is printed today.
  - When `hidden` is true, it prints only the "Layer 0 ingestion score" line and the "By check" pass rates, then `HOLDOUT_HIDDEN`. It prints no per-filing table, no FAILs, no UNVERIFIED and no wrong table numbers.
  - Splitting this out of `main` is what makes the hidden output testable.

- [ ] **Step 1: Write the failing ingestion tests** in `tests/evals/ingestion/test_scorecard_holdout.py`, using fake `FilingRun` values built in the test (one filing with a failed check and a wrong table number):
  - A hidden report contains the score line, the by-check lines and the hidden message. It contains neither the filing's label nor the failed check's detail, and no wrong-number row.
  - A visible report contains the label, the failure line and the wrong-number row, exactly as today.
  - `holdout_ticker_error`, imported from `evals.holdout_view`, refuses the first `HOLDOUT` ticker without the flag and allows it with the flag.
  - The diff against the baseline is never printed on a hidden run. A test captures the output with a saved baseline patched in and checks there is no "vs baseline" line.

- [ ] **Step 2: Run them and see them fail** with `docker exec finance_agent pytest tests/evals/ingestion/test_scorecard_holdout.py -v`.

- [ ] **Step 3: Implement the change.**
  - Create `evals/holdout_view.py` by moving the functions and messages; make `covers_holdout` public.
  - Point the extraction scorecard and its test at it.
  - In the ingestion scorecard:
    - add the flag;
    - call `holdout_ticker_error` right after parsing;
    - compute `hidden` and `warning` with the shared functions;
    - move the printing into `print_report`;
    - skip the baseline diff when hidden.
  - The per-filing progress line ("FY2025: <accession> filed <date>") stays. It names only the company and its SEC accession, never content.

- [ ] **Step 4: Run the new tests, `test_scorecard_scope.py` and the whole `tests/evals` folder.** Expected: all pass.

- [ ] **Step 5: Stage and ask for review.** Stage the five files, then ask the user. After their OK, commit with the message "fix(evals): the ingestion scorecard shows only aggregate scores for the holdout, like the extraction scorecard".

---

### Task 3: The sealed answer key and grading the holdout against it (commit 3)

**Files:**
- Create: `finance_agent_backend/evals/extraction/sealed_key.py`. It owns the slice format, the merge, loading the merged key, and turning one sealed cell into an answer.
- Modify: `finance_agent_backend/evals/extraction/compare.py`. Adds `Band.UNCLEAR`: a cell the sealed agent could not settle, left out of the score.
- Modify: `finance_agent_backend/evals/extraction/score.py`. `Score` gains an `unclear` count, which is left out of `graded` and shown in the text when it is non-zero.
- Modify: `finance_agent_backend/evals/extraction/filing_check.py`. `check_filing` takes an optional `sealed` argument: the sealed cells of this filing. When it is given, each field's answer comes from it instead of the SEC recipe.
- Modify: `finance_agent_backend/evals/extraction/scorecard.py`. For every filing of a holdout company, it loads the sealed key and passes that filing's cells. It stops with a clear message when the key does not exist, or when a holdout filing has no entry in it.
- Modify: `finance_agent_backend/evals/extraction/run.py`. It gains `--show-holdout-details`, and refuses a holdout ticker without it, using `holdout_ticker_error`. With the flag, it prints the warning and grades against the sealed key.
- Modify: `finance_agent_backend/.gitignore`. Adds `data/sealed/`.
- Create: `finance_agent_backend/tests/evals/extraction/test_sealed_key.py`.
- Modify: `finance_agent_backend/tests/evals/extraction/test_score.py`. Adds the UNCLEAR cases.

**Interfaces:**
- Consumes `HOLDOUT` (Task 1), and `holdout_ticker_error` and `holdout_warning` (Task 2).
- Produces, in `evals/extraction/sealed_key.py`:
  - `SEALED_DIR`, which is `finance_agent_backend/data/sealed`, and `MERGED_KEY_NAME`, which is `holdout_answer_key.json`.
  - `STATUSES`:
    - `agreed`: the tag value and the agent's reading match;
    - `decided`: they disagreed and the agent decided from the printed evidence;
    - `unclear`;
    - `not_in_filing`: the filing does not report the field.
  - A frozen dataclass `SealedCell` with `field` (a string), `value` (an optional float, in millions of $ or of shares, the same unit as `SecAnswer`) and `status`.
  - `merge_slices(directory)`. It reads every `<TICKER>.json` in the folder except the merged file and writes the merged file. It returns counts: filings, and cells by status.
  - `load_sealed_key(path)`, which returns a mapping from (ticker, fiscal year) to a mapping from field name to `SealedCell`. A missing file raises an error naming the path.
  - `sealed_answer(cell)`, which returns an optional `SecAnswer` and a flag for unclear.
    - `agreed` and `decided` become a `SecAnswer` whose value is the cell's value, with no terms and the note "sealed key".
    - `not_in_filing` becomes no answer, so the cell grades as NO KEY.
    - `unclear` sets the flag.
- The slice format, which part B's sealed agents must write: one JSON file per ticker, with `ticker`, `fiscal_year`, `period_end`, `built_on` and `cells`. `cells` is a list of objects with `field`, `value` and `status`, one for every field in `GROUPS` from `filing_check.py`.
- `check_filing(filing, us_gaap, sealed=None)` keeps its return value. With `sealed` given:
  - a field whose cell is `unclear` grades as `Band.UNCLEAR`, with no diagnose step;
  - every other field grades as today against the sealed answer, including the accepted-difference check, which never matches a holdout ticker.

- [ ] **Step 1: Write the failing tests.**

  In `tests/evals/extraction/test_sealed_key.py`, with slice files written to a temporary folder:
  - **A good merge.** Two slices with every field merge into one key. The counts by status match, and `load_sealed_key` returns both filings.
  - **Merge refusals.** The merge refuses, with an error naming the file and the rule but never a value, when:
    - a field from `GROUPS` is missing;
    - a field name is unknown;
    - a status is unknown;
    - an `agreed` or `decided` cell has no value;
    - a ticker is not in `HOLDOUT`;
    - two slices name the same ticker and year.
  - **Reading cells.** `sealed_answer` turns `agreed` and `decided` into an answer with the value, `not_in_filing` into no answer, and `unclear` into the flag.
  - **Grading with sealed cells.** `check_filing`, with `our_extraction`, `original_filing` and `diagnose` patched:
    - a filing whose sealed cells hold one `unclear`, one `not_in_filing` and the rest `agreed` grades as UNCLEAR, NO KEY and PASS or FAIL as the values say;
    - the SEC recipe function is never called for it (patch `sec_answer` and assert no call).
  - **Scorecard stops.** The scorecard's key lookup stops with "holdout key not built yet" when the merged file is missing. It stops with a message naming the ticker and year when a holdout filing has no entry.
  - **Eval and dev runs are untouched.** A run with no holdout filing never reads the sealed folder (patch the loader and assert no call).
  - **`run.py` guard.** `run.py`'s argument check refuses the first `HOLDOUT` ticker without `--show-holdout-details`.

  In `test_score.py`, UNCLEAR cells are neither passed nor graded, are counted in `unclear`, and appear in the text as "N UNCLEAR".

- [ ] **Step 2: Run them and see them fail**, with `docker exec finance_agent pytest tests/evals/extraction/test_sealed_key.py tests/evals/extraction/test_score.py -v`.

- [ ] **Step 3: Implement.**
  - Add the band and the score count.
  - Write `sealed_key.py`. Its command-line entry is `python -m evals.extraction.sealed_key --merge`, and it prints only the counts.
  - Add the `sealed` argument to `check_filing`.
  - Wire the scorecard: decide per filing whether its ticker is in `HOLDOUT`. If any is, load the key once.
  - Wire `run.py`.
  - Add the gitignore line.

- [ ] **Step 4: Ask point.** Ask the user whether a hidden holdout run keeps today's "By company" score lines or drops them (Review Focus 1). Add the test for the answer, then implement it.

- [ ] **Step 5: Check nothing changed.** Run the whole `tests/evals` folder and the extraction scorecard on the eval set, `docker exec finance_agent python -m evals.extraction.scorecard`. Expected: 98.0%, 0 regressed and 0 changed against the saved baseline. A `--holdout` run stops with "holdout key not built yet".

- [ ] **Step 6: Stage and ask for review.** Stage the nine files, then ask the user. After their OK, commit with the message "feat(evals): grade the holdout against a sealed answer key, with unsettled cells left out of the score".

---

### Task 4: Ingest the holdout blind and record the Layer 0 aggregate (no commit)

**Files:** none in the repo. Memory is updated.

- [ ] **Step 1: Dry run.** Run `docker exec -e SEC_USER_AGENT="..." finance_agent python -m evals.ingest_eval_set --tickers <the 12> --years 1 --dry-run`. Check that it lists exactly 12 filings, one per ticker. This makes no ingestion and spends no credits.
- [ ] **Step 2: Ingest.** Run the same command without `--dry-run`, in the background, and read only its progress lines. Expected: 12 filings downloaded and ingested.
  - A filing that fails after retries stays in the holdout. Record only "N of 12 failed to ingest", without the reason.
  - Mind the 8 GB machine: nothing else heavy should run at the same time.
- [ ] **Step 3: Layer 0 aggregate.** Run `docker exec finance_agent python -m evals.ingestion.scorecard --holdout` and read only the aggregate lines it prints.
- [ ] **Step 4: Update memory.** Record in `extraction-redesign.md` and `evals-done-properly.md`:
  - the 12 tickers;
  - the Layer 0 aggregate (filings clean, pass rate per check);
  - that part A is done;
  - that the sealed agents run after part B, at most 2 at a time.

  Report to the user with the fixed report template.
