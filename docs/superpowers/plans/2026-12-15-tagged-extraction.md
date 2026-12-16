# Tagged extraction (layers 1–4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Per the user's standing rule this plan describes changes, files and tests in words; it holds no code.

**Goal:** A second extractor that reads the 30 fields the Financial Auditor uses from the filing's own iXBRL facts, picks each by its position in a statement tree, guards it with maths, falls back to generic backups, and returns a value or a visible gap with its reason. It sits beside `extract.py`; the Auditor is not wired to it.

**Architecture:** One shared, judgement-free statement tree per filing (facts + presentation and calculation links, statements matched through ingestion's statement chunks), then auditor-owned field roles, maths checks, backups and a resolver under `financial_auditor/context/tagged/`, an adapter to today's `ExtractionResult`, and an eval scorecard that grades both extractors as correct / wrong / gap.

**Tech Stack:** Python 3.11, SQLAlchemy over `filing_facts` / `filing_linkbase_arcs` / `document_chunks`, pytest (unittest-style classes) in the `finance_agent` container.

**Spec:** `docs/superpowers/specs/2026-12-15-tagged-extraction-design.md` (commit 2ec7144).

## Global Constraints

- Branch `feat/tagged-extraction` from main cf266f0; one commit per verified task; one PR at the end.
- Field definitions follow `finance_agent_backend/evals/extraction/answer_key/README.md` exactly (captive finance consolidated; leases are not debt; interest = debt interest only; operating income never derived; a figure tagged only outside the statements is not a statement line).
- No ticker, company name or company caption in any rule file under `financial_auditor/context/tagged/` or in `app/services/statement_tree.py`. Tag families come from the us-gaap taxonomy; label words are generic accounting words.
- Maths tolerance comes from each fact's `decimals` (sum of the terms' rounding half-units). The only fixed ratio is period-end shares between 0.7 and 1.3 times diluted (spec section 3).
- No LLM call, no SEC download, no ingestion change, no change to `extract.py` or the Auditor's wiring, no change to the answer key.
- Holdout: never open `data/sealed/`; the tagged scorecard runs on the holdout once, at the end (Task 9), after asking the user, and reports aggregate counts only. Nothing in the holdout's output names a filing.
- Develop on the eval set, check on dev. A rule change is justified by a generic accounting reason, never by one filing's caption.
- Tests run inside the container: `MSYS_NO_PATHCONV=1 docker exec -w /app finance_agent python -m pytest <path> -q` (pytest is installed in the container; reinstall with pip if the container was recreated).
- Long eval runs: `python -u` with no pipe into grep or tail.

## Review Focus

1. **A role without calculation links** (3 of 75 income statements have under half their concepts in a calculation role): checks must come back "not checkable", the value still picked with that signal, never "broken". Pinned in Task 2 and Task 4.
2. **The same concept and period tagged twice** (rounded text copy, nested tag, a statement and a note printing the same line): equal values collapse to the most precise fact; different values make the line conflicted and the field "ambiguous". Pinned in Task 1 and Task 4.
3. **Non-annual and dimensioned facts**: a fourth-quarter column, a segment member or a share-class member must never stand in for the consolidated annual value; annual = duration of about a year ending on the period end. Pinned in Task 1.
4. **Negated presentation labels** (`negatedLabel` on capex or tax lines): the value keeps the taxonomy sign; the preferred label only marks how it was printed. Pinned in Task 3.
5. **A filing with no matched statement chunk** (ingestion missed a statement): the tree has no role for it, its fields come back as gaps ("no tag") with no exception, and the other statements still extract. Pinned in Task 1 and Task 4.

---

### Task 1: Statement tree

**Files:**
- Create: `finance_agent_backend/app/services/statement_tree.py`
- Test: `finance_agent_backend/tests/test_statement_tree.py`

**Interfaces:**
- Consumes: `FilingFact`, `FilingLinkbaseArc`, `Document`, `DocumentChunk` (models); chunk metadata key `statement` (income_statement | balance_sheet | cash_flow).
- Produces:
  - `TreeFact`: concept, value, period start/end, dimensions, unit, decimals, hidden, text, chunk id, row label, fact id.
  - `Line`: concept, printed row label, preferred label role, presentation depth and order, its undimensioned annual or instant value per period (a mapping period-end date → `TreeFact`), its dimensioned members (member → `TreeFact`, for share classes), a `conflict` flag, presentation children in order, calculation children as (weight, concept).
  - `Role`: role URI, the ordered lines, the root lines, and whether it has calculation links.
  - `FilingTree`: ticker, fiscal year, period end, statement roles (kind → `Role`), the balance sheet's parenthetical role (or none), every other role by URI (notes), and lookups: facts by concept, line by concept within a role.
  - `build_tree(facts, arcs, statement_chunks, period_end)` → `FilingTree` (pure, no DB).
  - `load_tree(ticker, fiscal_year)` → `FilingTree` or None when the document or its facts are missing (reads the DB once per table).

- [ ] **Step 1: Write the failing tests** (`TestBuildTree`, synthetic facts and arcs only):
  - lines come out in presentation order and depth, roots first, children under their parent;
  - calculation children carry their +1 / −1 weights, and a calculation role is matched to a presentation role by concept overlap, not by URI;
  - the statement role for each kind is the presentation role covering most of that statement chunk's concepts; the balance-sheet parenthetical role is the role covering most of the chunk's remaining concepts (share counts, par value);
  - annual values: a duration of 350–380 days ending on the period end is the current year; the two prior years are found the same way one and two years back; a 90-day fourth-quarter fact is ignored;
  - dimensioned facts never become a line's value; they appear only as members;
  - two facts for the same concept and period with equal value keep the one with the most decimals; with different values the line is marked conflicted and keeps both;
  - a statement kind with no chunk (or a chunk whose concepts match no role) is simply absent from the statement roles;
  - hidden facts count as values but are flagged hidden.
- [ ] **Step 2: Run the tests and see them fail** (module missing).
- [ ] **Step 3: Implement** `build_tree` and the data types, then `load_tree` (one query each for the document, its statement chunks, its facts and its arcs).
- [ ] **Step 4: Run the tests and see them pass.**
- [ ] **Step 5: Real-data probe (no commit of the probe):** a scratchpad script runs `load_tree` over all 71 filings and prints, per statement kind, how many filings got a role, the median share of the chunk's concepts the role covers, and how many have calculation links. Expected from the 2026-12-15 probe: 71/71 balance sheets and cash flows, 75 income statement chunks over 71 filings, calculation coverage ≥ 50% for 71/72 of them. Record the numbers in the task report.
- [ ] **Step 6: Commit** — `feat(statements): a statement tree per filing from its tagged facts and linkbases`.

### Task 2: Maths checks

**Files:**
- Create: `finance_agent_backend/app/agents/specialized/financial_auditor/context/tagged/__init__.py` (empty door for now), `.../tagged/maths.py`
- Test: `finance_agent_backend/tests/financial_auditor/context/tagged/test_maths.py` (plus `__init__.py` files for the new test folders)

**Interfaces:**
- Consumes: `FilingTree`, `Line`, `TreeFact` from Task 1.
- Produces:
  - `CheckResult` enum: HELD, BROKEN, NOT_CHECKABLE.
  - `Check`: name, period, total term, list of (weight, term name, value, decimals), result, difference, tolerance.
  - `tolerance(decimals_list)` → float in the facts' unit (half a unit of the stated precision per term; an INF or missing precision counts 0).
  - `evaluate(name, period, total, terms)` → `Check` (NOT_CHECKABLE when any term or the total is missing).
  - `calculation_checks(tree, role, period)` → list of `Check`, one per calculation parent in that role with a value.
  - `IDENTITIES`: the named field identities of spec section 3, each as a total field and weighted term fields, evaluated by `identity_checks(values_by_field, decimals_by_field, period)` → list of `Check`.

- [ ] **Step 1: Write the failing tests:**
  - tolerance: three terms in millions (decimals −6) give 1.5 million; a term with no decimals adds nothing;
  - a parent equal to its weighted children within tolerance is HELD; off by more is BROKEN with the signed difference; a missing child is NOT_CHECKABLE (never BROKEN);
  - a role with no calculation links yields no checks at all (Review Focus 1);
  - each identity: assets = liabilities + mezzanine + equity incl. minority interests; revenue − cost = gross profit; total net income − minority share = attributable; operating + investing + financing + FX = change in cash; period-end shares within 0.7–1.3 of diluted; each HELD on a consistent set and BROKEN when one term is moved.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement** `maths.py`.
- [ ] **Step 4: Run and see them pass.**
- [ ] **Step 5: Commit** — `feat(auditor): maths checks for tagged extraction (identities and the filing's calculation links)`.

### Task 3: Field roles framework and the income statement fields

**Files:**
- Create: `.../tagged/roles.py` (the role type, candidate search, tag families), `.../tagged/fields.py` (the 30 field definitions; this task fills the income statement ones)
- Test: `tests/financial_auditor/context/tagged/test_roles.py`, `tests/financial_auditor/context/tagged/test_income_fields.py`, `tests/financial_auditor/context/tagged/test_no_company_rules.py`

**Interfaces:**
- Consumes: `FilingTree`, `Line`, `TreeFact`.
- Produces:
  - `Candidate`: field name, value (expense-positive or as-reported per README), the line(s) and facts behind it, source (TAG, COMPANY_TAG, SUM, DERIVED, TABLE), and a short reason.
  - `FieldRole`: field name, statement kind (or note), section, position kind (TOP_LINE, SUBTOTAL, LINE_IN_SECTION, SUM_OF_LINES, SHARE_COUNT), tag family (ordered us-gaap concepts used as hints, never as the only test), generic label words for company-made tags, sign rule, `absent_means_zero`, and the identities it takes part in.
  - `candidates(tree, role, period)` → list of `Candidate`.
  - `FIELD_ROLES`: ordered mapping of field name → `FieldRole`; this task adds revenue, cost of revenue, gross profit, operating expenses, operating income, interest income, interest expense, pretax income, income tax expense, net income total, net income attributable, weighted diluted shares.

- [ ] **Step 1: Write the failing tests** (tiny synthetic trees):
  - revenue = the top line: when a revenue-family line is the calculation parent of a contract-revenue line plus another income line, the parent is the candidate, not the child;
  - revenue excludes "other income" and equity income printed in the same revenues block (README);
  - pretax = the line tax is subtracted from in the calculation of net income: with equity income added after tax, pretax excludes it;
  - operating income: absent line → no candidate (never derived); present → the line;
  - interest expense: a finance-lease interest line or capitalized interest beside it is not added; interest income is never netted;
  - income tax: a `negatedLabel` presentation keeps the fact's taxonomy sign (Review Focus 4);
  - a company-made concept at the top-line position whose label holds generic revenue words is a COMPANY_TAG candidate; a company-made concept elsewhere is not;
  - two different-valued lines matching one role give two candidates (the resolver, not the role, decides);
  - guard test `test_no_company_rules`: scans `tagged/*.py` and `statement_tree.py` for any ticker of `EVAL_SET`, `DEV_SET` or `HOLDOUT` (word-bounded, case-sensitive) and for company names from the eval company list; fails on any hit.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement** `roles.py` and the income statement entries in `fields.py`.
- [ ] **Step 4: Run and see them pass.**
- [ ] **Step 5: Commit** — `feat(auditor): field roles read from the statement tree, income statement fields`.

### Task 4: Resolver, adapter and the three-number scorecard (first end-to-end slice)

**Files:**
- Create: `.../tagged/resolve.py`, `.../tagged/adapter.py`; fill `.../tagged/__init__.py` with the door: `extract_tagged(ticker, fiscal_year, target_years)` → `ExtractionResult`
- Modify: `finance_agent_backend/evals/extraction/score.py` (add correct / wrong / gap counts), `evals/extraction/filing_check.py` (choose the extractor), `evals/extraction/scorecard.py` (`--extractor tagged|names`, three numbers, gap-reason tally, "maths-checked, not graded" list), `evals/extraction/baseline.py` (baseline path per extractor; tagged → `evals/baselines/extraction_tagged.json`)
- Test: `tests/financial_auditor/context/tagged/test_resolve.py`, `.../test_adapter.py`, `tests/evals/extraction/test_score.py`, `tests/evals/extraction/test_filing_check.py`, `tests/evals/extraction/test_baseline.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `Status` enum: PICKED, NOT_REPORTED, GAP_NO_TAG, GAP_MATHS_BROKE, GAP_AMBIGUOUS, GAP_BACKUP_NOT_CONFIRMED.
  - `FieldResult`: field, period, value or None, status, source, reason, the chosen candidate, rejected candidates, checks (list of `Check`).
  - `resolve_filing(tree, periods)` → mapping (field, period) → `FieldResult`. Order per field: candidates from tags → position filter → maths (spec section 3 rules: alternative candidate that makes a broken check hold is picked, else every field of the broken check is a gap) → backup hook (empty until Task 7).
  - `to_extraction_result(results, tree, fiscal_year, target_years)` → `ExtractionResult` with `annual`, `balance`, `field_provenance` (status, source, reason, fact ids, chunk ids per field), `missing_fields` and `warnings` filled the way the Auditor reads them today, `citations` from the chunks behind picked facts, `clean_tables` from today's renderer over the statement chunks.
  - `Score` gains `correct`, `wrong`, `gap` (gap = no value from the extractor; wrong = a value outside PASS); its string shows all three. `Band` is unchanged.
  - `check_filing(filing, cells, key_name, extractor="names")`.

- [ ] **Step 1: Write the failing tests:**
  - resolver: one candidate, checks held → PICKED; one candidate, no checkable maths → PICKED with NOT_CHECKABLE recorded (Review Focus 1); two equal candidates → PICKED; two different candidates and maths picks one → PICKED with reason; maths cannot choose → GAP_AMBIGUOUS; a broken identity with no alternative → every field in it GAP_MATHS_BROKE; a conflicted line (Review Focus 2) → GAP_AMBIGUOUS; an empty role in a complete statement → NOT_REPORTED (0 for minority interests); no statement role at all → GAP_NO_TAG for its fields, other statements unaffected (Review Focus 5);
  - adapter: a resolved filing gives `to_tool_kwargs()` with the same keys and year layout `extract.py` produces for the same values; a gap leaves the key out and lists it in `missing_fields` exactly as today;
  - score: PASS → correct; MINOR / MAJOR / CRITICAL with a value → wrong; no value → gap; NO KEY and UNCLEAR left out as today;
  - filing check: `extractor="tagged"` calls `extract_tagged`, `"names"` keeps today's path;
  - baseline: each extractor saves to and loads from its own file; the names file is untouched by a tagged run.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement** resolver, adapter, door and the eval changes.
- [ ] **Step 4: Run the new tests and the whole `tests/evals/extraction` folder; all pass.**
- [ ] **Step 5: First real run (eval set only):** `python -u -m evals.extraction.scorecard --extractor tagged`, and the same with `--extractor names`. Expect income-statement fields to score and every other field to show as gaps ("no tag" until their tasks land). Record correct / wrong / gap for both in the task report; do not save a baseline yet.
- [ ] **Step 6: Commit** — `feat(auditor): resolve tagged fields to values or reasoned gaps; scorecard grades correct, wrong and gap`.

### Task 5: Cash flow fields

**Files:**
- Modify: `.../tagged/fields.py` (operating cash flow, capital expenditures, D&A, stock-based compensation, deferred income taxes)
- Test: `tests/financial_auditor/context/tagged/test_cash_flow_fields.py`

**Interfaces:**
- Consumes: `FieldRole`, `candidates`, resolver (Tasks 3–4).
- Produces: five more `FIELD_ROLES` entries.

- [ ] **Step 1: Write the failing tests** (synthetic trees):
  - operating cash flow = the operating-activities subtotal; with a continuing-operations subtotal and a discontinued line printed apart, the continuing subtotal;
  - D&A = the add-back line(s) among operating adjustments, two lines (depreciation; amortization of intangibles) summed; amortization of contract costs, debt costs or right-of-use assets is not D&A; a narrower D&A fact found only in a note role is never chosen over the add-back;
  - capex = gross purchases of property and equipment in investing activities (with intangibles when in the same line; equipment leased to others included), before sale proceeds; positive;
  - SBC = the operating add-back; with none printed, the note's expense line (pre-tax); an after-tax-only figure is not used;
  - deferred income taxes = the operating add-back;
  - a company-made D&A concept at the add-back position with generic "depreciation" words is a COMPANY_TAG candidate.
- [ ] **Step 2: Run and see them fail.** **Step 3: Implement.** **Step 4: Run and see them pass.**
- [ ] **Step 5: Eval run** (`--extractor tagged`, eval set): record the free-cash-flow group's correct / wrong / gap; each wrong cell gets a one-line generic cause in the task report (no fix that names a company).
- [ ] **Step 6: Commit** — `feat(auditor): cash flow fields for tagged extraction`.

### Task 6: Balance sheet fields

**Files:**
- Modify: `.../tagged/fields.py` (cash, marketable securities, receivables, inventories, payables, current assets, current liabilities, total assets, stockholders' equity, minority interests, short-term debt, long-term debt)
- Test: `tests/financial_auditor/context/tagged/test_balance_fields.py`

**Interfaces:**
- Consumes: Tasks 3–5.
- Produces: twelve more `FIELD_ROLES` entries.

- [ ] **Step 1: Write the failing tests:**
  - totals: current assets, current liabilities, total assets, parent equity (before minority interests) are the subtotal lines;
  - cash excludes restricted cash; when only a combined cash-and-restricted line exists, it is used and the reason says so;
  - receivables = trade receivables net; a combined "accounts and notes" line gives way to a trade line when one is tagged;
  - payables = trade payables; a combined "payables and accrued" line gives way to a narrower payables fact when tagged, else used with the reason;
  - inventories absent in a complete balance sheet → NOT_REPORTED;
  - minority interests = equity line + redeemable mezzanine line, each once; none → 0;
  - debt: short-term = commercial paper + short-term borrowings + current portion of long-term debt; long-term = non-current long-term debt; finance-lease amounts removed when tagged apart; a note fact repeating a balance-sheet line is not added twice; captive-finance borrowings included;
  - marketable securities = current + non-current marketable / short-term investment lines; a long-term investment line with no marketable breakdown is not counted (the cell is the README's `unclear` case, so the role returns no candidate from it);
  - the balance identity checks the totals.
- [ ] **Step 2: Run and see them fail.** **Step 3: Implement.** **Step 4: Run and see them pass.**
- [ ] **Step 5: Eval run:** record valuation-bridge and working-capital groups, generic causes for wrong cells.
- [ ] **Step 6: Commit** — `feat(auditor): balance sheet fields for tagged extraction`.

### Task 7: Share counts and the backup layer

**Files:**
- Create: `.../tagged/backup.py`
- Modify: `.../tagged/fields.py` (period-end shares outstanding), `.../tagged/resolve.py` (call the backup when no tag candidate exists)
- Test: `tests/financial_auditor/context/tagged/test_shares.py`, `tests/financial_auditor/context/tagged/test_backup.py`

**Interfaces:**
- Consumes: Tasks 1–6; `StatementGrid` / `parse_statement_table` from `app/services/financial_tables.py` for the generic table reader.
- Produces:
  - `backup_candidates(tree, role, period, statement_chunks)` → list of `Candidate`, in order: calculation-confirmed sums of tagged parts; derivations (issued − treasury; sum of share-class members); the generic table reader (row found by generic label words in the statement chunk, value from the period's column).
  - Resolver rule: a backup candidate is PICKED only when at least one `Check` with it is HELD; otherwise GAP_BACKUP_NOT_CONFIRMED.
  - `GENERIC_LABEL_WORDS`: one small mapping of field → plain accounting words, the only label words in the tagged package.

- [ ] **Step 1: Write the failing tests:**
  - period-end shares: the balance-sheet-date count from the parenthetical role; a cover-page count dated later is never used; share classes as members are summed; with no outstanding count, issued − treasury;
  - weighted diluted shares from the fiscal-year duration fact; a quarterly diluted count is ignored;
  - backup order is respected; a calculation-confirmed sum is preferred over a table read;
  - a table-reader value with a HELD check is PICKED with source TABLE; with no HELD check → GAP_BACKUP_NOT_CONFIRMED;
  - the backup never runs when a tag candidate exists;
  - `GENERIC_LABEL_WORDS` contains no ticker or company caption (covered by the guard test).
- [ ] **Step 2: Run and see them fail.** **Step 3: Implement.** **Step 4: Run and see them pass.**
- [ ] **Step 5: Eval run:** all 24 graded checks now produced; record the three numbers per group and the gap-reason tally.
- [ ] **Step 6: Commit** — `feat(auditor): share counts and a maths-confirmed backup for tagged extraction`.

### Task 8: Prior years across filings, dev check, baseline

**Files:**
- Modify: `.../tagged/__init__.py` / `adapter.py` (read up to two older filings' trees only for years the newest does not tag; record restatements in `cross_filing_differences`)
- Modify: `evals/baselines/extraction_tagged.json` (created by `--save-baseline`)
- Test: `tests/financial_auditor/context/tagged/test_years.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `extract_tagged` covering the Auditor's full window; the saved tagged baseline.

- [ ] **Step 1: Write the failing tests:** the newest filing wins for every year it tags; an older filing fills only missing years (the third balance-sheet year); the same field and year with different values in two filings adds one `cross_filing_differences` entry and keeps the newest value; a missing older filing leaves the year out with today's warning wording.
- [ ] **Step 2: Run and see them fail.** **Step 3: Implement.** **Step 4: Run and see them pass.**
- [ ] **Step 5: Eval and dev runs** with both extractors (`--extractor tagged`, `--extractor names`, then each with `--dev`). Fix only with generic reasons; each fix gets its own test. Then `--extractor tagged --save-baseline` (eval set).
- [ ] **Step 6: Full suite:** `python -m pytest tests -q`; the only failures allowed are the 12 that also fail on main (9 golden snapshot drift, 3 FY2026-in-DB tests).
- [ ] **Step 7: Commit** — `feat(auditor): tagged extraction reads prior years from older filings; first tagged baseline`.

### Task 9: Holdout run (once), memory, PR

**Files:**
- Modify: memory notes only (outside the repo); PR description.

- [ ] **Step 1: Ask the user** before running the holdout: the run is `--extractor tagged --holdout` and `--extractor names --holdout`, aggregate counts only.
- [ ] **Step 2: Run both** and compare with the three agreed targets: tagged wrong % below names'; tagged correct % ≥ names' (88.0% today); eval-to-holdout gap smaller than about 6–7 points. Report aggregate numbers only, no filing named.
- [ ] **Step 3: Update memory** (`extraction-redesign.md`, MEMORY.md index line): results, targets met or not, what Part E inherits (gap reasons and their counts).
- [ ] **Step 4: Push and open the PR** after the user's OK: title and body describe the change only (no plan labels), ending with the Claude Code line.
