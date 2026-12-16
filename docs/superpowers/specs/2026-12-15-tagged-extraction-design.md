# Tagged extraction: layers 1–4 (tags, position, maths, backup)

Date: 2026-12-15. Status: design agreed in conversation, waiting for review of this spec.

## Why

The Financial Auditor's extractor (`financial_auditor/context/extract.py`) finds line items by row-name patterns, and many of those patterns are company captions ("sales to customers", "profit of consolidated and affiliated companies"). Scored against the reviewed answer key it reads 94.7% on the eval set, 88.6% on dev and 88.0% on the unseen holdout: the 6–7 point drop is the overfit. The company's own iXBRL tags were right in 1,345 of 1,346 checked values (2026-12-09 investigation); the errors came from choosing and combining tags, which position and maths can guard.

Goal, in the user's words: extract as accurately as possible, and never give false confidence. Every number is either right or a visible gap.

This is part D of five:

| Part | What | State |
|---|---|---|
| A | New holdout, drawn and ingested blind | merged (PR #35) |
| B | Reviewed answer key (frozen eval/dev key, sealed holdout key) | merged (PR #36) |
| C | Tagged-fact store: `filing_facts`, `filing_linkbase_arcs` | merged (PR #37) |
| **D** | **Layers 1–4 in code: tags → position → maths → backup** | this spec |
| E | Layers 5–6: confidence call and decision rule, then the Auditor switch | later |

## Decisions

| Question | Decision |
|---|---|
| Where the output goes | Built beside `extract.py`, graded by the eval scorecard only. The Auditor switches once, after part E |
| Which fields | Every field the Auditor reads (30 output fields; 24 graded checks, `total_debt` = short + long term). The rest are maths-checked, not graded |
| Backup | Generic rules only. No company captions carried over from `extract.py` |
| Scoring | Three numbers: correct, wrong, gap. Both extractors graded the same way |
| Approach | Build each statement as a tree first, then read fields as roles off the tree |
| Backup strictness | Conservative: a backup value is used only when a maths check holds with it |

### Evidence behind the backup scope

Of the 1,340 graded eval/dev values, checked against `filing_facts` (one undimensioned fact on the year-end date):

| What holds the key's value | Cells | Where they concentrate |
|---|---|---|
| One standard us-gaap tag | ~1,220 (91%) | every field |
| One company-made tag (e.g. `msft:DepreciationAmortizationAndOther`) | 16 | D&A 7, cash 2, pretax 2 |
| No single tag | ~108 | debt 45, period-end shares 21, marketable 12, minority interests 8, equity 6 |

Most "no single tag" cells are sums of tags (debt = commercial paper + current + non-current long-term debt). True untagged values are few: about 16 printed values plus derived share counts.

## Design

### 1. Units

| Unit | Place | Job |
|---|---|---|
| Statement tree | `app/services/statement_tree.py` (shared, no finance judgement) | Loads one filing's facts and linkbase arcs and builds, per presentation role, an ordered tree of lines: concept, printed label, value per period, calculation children with weights. The role that is the income statement / balance sheet / cash flow comes from ingestion's existing statement pick, by matching facts to their chunk; the tree guesses nothing new |
| Field rules | `financial_auditor/context/tagged/fields.py` | The 30 fields, each a generic role (section 2) |
| Maths | `tagged/maths.py` | Identities and the company's calculation links; each check returns held, broken or not checkable (section 3) |
| Backup | `tagged/backup.py` | Calc-confirmed sums, derivations, the table reader with generic label words |
| Resolver | `tagged/resolve.py` | Per field, in order: tags → position → maths → backup. Returns a field result: value or gap, status, reason, rejected candidates and the facts behind each |
| Adapter | `tagged/` (same package) | Fills the `ExtractionResult` the Auditor reads today. Status and evidence go into `field_provenance`; citations come from the chunks the picked facts sit in; the clean statement tables keep today's renderer |

The Auditor is not wired to the new path in part D.

### 2. Field rules (position)

Every field is a role made of three things:

1. **Statement and section**: income statement; operating, investing or financing activities; current assets, and so on.
2. **Place in the structure**: top line, subtotal, or a line inside a section, read from the presentation and calculation links.
3. **A family of standard us-gaap tags as a hint**: e.g. revenue = `Revenues`, `RevenueFromContractWithCustomer…`, `SalesRevenueNet`. Families are written from the us-gaap taxonomy, never from eval misses.

Four kinds of rule:

| Kind | Fields | Rule notes |
|---|---|---|
| Structural totals | total assets, current assets, current liabilities, equity before minority interests, net income total, net income attributable, operating cash flow, pretax income, revenue | Pretax = the line tax is subtracted from to reach net income, so equity income below the tax line is not in pretax. Revenue = the top line; a `Revenues` calculation parent over contract revenue + other income wins. Operating cash flow = the continuing-operations subtotal when discontinued operations are printed apart (answer-key README rule) |
| Single line in a section | cash, receivables, inventories, payables, capex, D&A, SBC, deferred taxes, interest expense, interest income, income tax, cost of revenue, gross profit, operating expenses, operating income | D&A = the add-back inside operating activities, not a narrower note figure |
| Sums of lines | short-term debt, long-term debt, marketable securities, minority interests | Debt = borrowing lines in current and non-current liabilities, net of finance leases when tagged apart. Minority interests = equity line + redeemable (mezzanine) line. Marketable securities follow the README rule |
| Share counts | weighted diluted shares, period-end shares outstanding | Diluted = the weighted-average diluted fact for the fiscal year. Period-end = the count on the balance-sheet date; cover-page counts on a later date are not used; otherwise issued − treasury or the sum of share classes |

Rules that apply to every field:

- **Company-made tags** (`msft:`, `cvx:` …) are accepted when they sit exactly at the role's position and their calculation links fit (e.g. a line among the operating-activity adjustments whose label carries the generic word "depreciation").
- **Signs**: us-gaap values are already signed by the taxonomy (capex outflow positive, expense positive); no guessing from brackets. Company-made tags are oriented by their calculation weight under their parent.
- **Ambiguity**: two candidates at the role with different values make a gap ("ambiguous") unless the maths leaves exactly one. No "first match wins".
- **Definitions** follow `evals/extraction/answer_key/README.md`, so the rules and the key share one definition per field (captive finance consolidated; interest = debt interest only, finance-lease interest excluded; and so on).
- **Years**: the newest filing's facts give three years of income statement and cash flow and two of balance sheet. Older filings (up to two) fill only the years the newest does not tag. The same year tagged in two filings with different values is recorded as a restatement in `cross_filing_differences`, as today.

### 3. Maths, backup and gaps

**Tolerance.** Each fact carries `decimals` (e.g. −6 = millions). A check holds when the difference is within the sum of its terms' rounding half-units. No tuned percentages.

**Checks.**

| Statement | Checks |
|---|---|
| Balance sheet | assets = liabilities + mezzanine + equity incl. minority interests; current assets and current liabilities = their lines (calculation links) |
| Income statement | revenue − cost = gross profit; pretax − tax ± the lines below tax the calculation links show = net income total; total − minority share = attributable |
| Cash flow | operating + investing + financing + FX = change in cash, against the statement's own ending cash line; operating = its calculation children |
| Company calculation links | every parent = weighted sum of its children, per period |
| Shares | period-end between 0.7 and 1.3 times diluted |

**Effect on a field.**

- All of a field's checks held or not checkable → picked. Every check result is stored as a signal for part E; "not checkable" is recorded, never hidden.
- A check broke → the resolver tries the field's other candidates. Exactly one that makes the check hold → picked, with the reason. Otherwise every field in the broken check becomes a gap ("maths broke"): a broken check cannot say which term is wrong.

**Backup** runs only when the tags give no candidate at the role, in this order: sums of tagged parts that the calculation links confirm; derivations (issued − treasury, sum of share classes); the table reader with generic label words. A backup value is picked only if at least one maths check holds with it; otherwise gap ("backup not confirmed"). A few right numbers may stay gaps; part E can recover them.

**Statuses.**

| Status | Meaning |
|---|---|
| picked | from a tag, a company-made tag, a sum, a derivation or the table reader (the source is recorded) |
| not reported | the role is empty in a complete statement tree (no inventories). Minority interests read 0, as today |
| gap: no tag | no candidate at the role and no backup |
| gap: maths broke | a check broke and no single candidate fixes it |
| gap: ambiguous | two candidates at the role, maths cannot choose |
| gap: backup not confirmed | a backup value with no maths check holding |

Every status carries the facts or rows behind it: the input part E scores.

### 4. Testing and evals

**Unit tests** use small hand-built facts and arcs, no database and no LLM:

- statement tree: order, nesting, calculation weights, matching to statement chunks;
- field rules: one or two tiny trees per rule kind, including the known traps written generically (revenue parent over contract revenue, equity income below tax, a narrower D&A note figure, finance leases inside debt, share classes);
- maths: held, broken, not checkable, the `decimals` tolerance;
- resolver: each status path;
- adapter: fills `ExtractionResult` as the Auditor expects;
- guard: no ticker and no company caption in any rule file.

**Evals.**

- The extraction scorecard gets `--extractor tagged|names`. Both are graded on the same filings with correct / wrong / gap per field, group and set, plus a tally of gap reasons. A missing value from the names extractor counts as a gap.
- The ungraded fields are listed as "maths-checked, not graded".
- New baseline `evals/baselines/extraction_tagged.json`; the names baseline stays.
- Discipline: develop on eval, check on dev. The holdout runs once, at the end, aggregate counts only. A fix after that run must come from eval/dev evidence and generic reasoning, and a second holdout run needs the user's OK.

**Success targets (agreed).**

1. Holdout **wrong %** of the tagged extractor is lower than the names extractor's.
2. Holdout **correct %** is at least the names extractor's (88.0% today).
3. The eval-to-holdout gap shrinks from about 6–7 points.

### 5. Delivery

Branch `feat/tagged-extraction` from main (cf266f0). Implementation plan first, then one commit per verified task and one PR. Memory updated as work moves. No SEC downloads: every input is already in the database.

## Out of scope

- Part E: the Jev confidence call and the decision LLM.
- Wiring the Auditor to the new path.
- XBRL US DQC rules and Arelle.
- Ingestion changes.
- Changing the answer key.
