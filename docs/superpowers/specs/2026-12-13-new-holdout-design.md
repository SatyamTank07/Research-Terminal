# New unseen holdout for the extraction redesign

Date: 2026-12-13. Status: design agreed in conversation, waiting for review of this spec.

## Why

The extraction redesign replaces the name-list line-item reader with tags → position → maths → backup → confidence → decision. To judge it, we need companies no rule was ever shaped on. The current holdout (COST, NKE, CSCO, VZ, UNP, MCD) no longer counts: a review agent read the NKE, UNP and MCD extraction details on 2026-12-08. It is also small. 6 filings × 24 fields = 144 cells, so one wrong cell moves the score about 0.7 points.

This is part A of five. The order is agreed:

| Part | What |
|---|---|
| **A** | Draw and ingest the new holdout without looking at it; build the slot for its sealed answer key |
| B | Correct the answer key: 19 recipe errors, 14 definitions, 90 values with no tag |
| C | Store each filing's tagged facts (the tags plus the sum-rule and line-order files) |
| D | Layers 1–4 in code |
| E | Layers 5–6: confidence call and decision rule, calibrated on B's key |

Part A comes first so that no later rule is tuned on the holdout.

## Decisions

| Question | Decision |
|---|---|
| Size | 12 companies, latest 10-K each (288 cells, about 0.35 points per cell) |
| Old holdout | Joins the dev set (dev grows to 12). Seen, scored on request, never in a baseline |
| How companies are chosen | Seeded random draw from the S&P 500, spread by sector |
| A drawn filing that ingests badly | Stays in. Its missing cells count as misses. Ingestion is not fixed for it |
| Who checks the holdout's answer key | One fresh agent per filing, at most 2 running at a time, writing to a sealed location |

## Design

### 1. The draw

**Source list.** A dated snapshot of the S&P 500 is committed under `evals/`, holding ticker, name, GICS sector and CIK. It is fetched once and pinned, so the draw can be repeated.

**Who is eligible.** Code applies these filters in order:
1. Financials and Real Estate are dropped. A free-cash-flow DCF does not fit banks, insurers or REITs; this is the same rule the eval set follows.
2. Every company already in the eval set or the dev set is dropped.
3. Share classes of one company (the same CIK, e.g. GOOG / GOOGL) count once.
4. Captive-finance filers on a short named list (F, GM, PCAR) are dropped, each with a written reason. The debt definition for a finance arm is still an open decision, and these filers would blur the score.

**The draw.**
- The seed is `20261213`, kept in code.
- Each of the 9 sectors' eligible tickers is sorted, shuffled with the seed, and the first is taken.
- 3 more are drawn the same way from the leftover pool across all 9 sectors.
- The script prints only tickers and company names.

**Substitution.** A company with no 10-K on EDGAR is replaced by the next ticker in its sector's shuffled order, and the skip is logged. This is the only automatic substitution: a weak or unusual filing is never a reason to skip.

**Result.** The 12 tickers replace `HOLDOUT` in `evals/ingest_eval_set.py`, each with a one-line description of the business, like today.

### 2. Ingestion, kept blind

**Ingesting.** The 12 latest 10-Ks are downloaded and ingested in one run of the existing `python -m evals.ingest_eval_set --tickers <the 12>`. Only its progress lines are read: downloaded, ingested, retried, failed. The cost is about 12 filings of embedding credits on the gateway.

**Ingestion scorecard.** A `--holdout` run behaves the way the extraction scorecard already does:
- it prints aggregate pass rates per check, never per-filing details;
- `--ticker <holdout company>` is refused unless `--show-holdout-details` is passed, which prints a warning that the holdout is no longer clean;
- it never joins a baseline.

**Failures.** A holdout filing that fails a check stays in the set. Memory records only the aggregate (for example "2 of 12 holdout filings fail the statement check"), never which filing failed or why.

**Old holdout.** COST, NKE, CSCO, VZ, UNP and MCD move into `DEV_SET`, and its comment says they were seen. Their filings are already stored, so nothing is re-ingested.

### 3. The sealed answer key

The key is built at the end of part B, because it must use the corrected field definitions. Part A builds only the slot and the scorecard path.

**The agents.**
- Each holdout filing gets its own fresh agent (opus, high effort). At most 2 run at the same time, so the 12 filings take 6 rounds.
- All of them get the same written instructions: the field definitions, the corrected tag recipes, and the rule for settling a disagreement.
- For each of the 24 fields, the agent:
  1. reads the printed statements with the tags stripped, as in the independent check of 2026-12-09;
  2. compares that reading with the value the SEC tags give through the recipes;
  3. if the two agree, records the value;
  4. if they disagree, decides from the printed evidence and writes down why;
  5. if it remains unclear, marks the cell "unclear".

**Where it lives.** Each agent writes only `data/sealed/<TICKER>.json`. Code merges the slices into `data/sealed/holdout_answer_key.json`, with no further judgement. The agents' explanations go into `data/sealed/notes.md`, which is for the user. `data/sealed/` is gitignored, as `data/sec_filings/` already is, so the key never shows up in a diff.

**Who sees what.** Each agent's reply to the session is counts only: cells built, agreements, own calls, unclear cells. The session never opens `data/sealed/`.

**Scoring.**
- A `--holdout` extraction run grades against the sealed key when it exists. Before that, it refuses with "holdout key not built yet".
- Unclear cells are left out of the score and reported as a separate count.
- Output stays aggregate-only.
- Eval and dev runs are unchanged.

## Tests

All tests are hermetic: no SEC or web calls, and the draw tests use a small fake snapshot.
- **Draw:**
  - each filter removes what it should;
  - the same seed gives the same 12;
  - exactly 1 company per sector plus 3 extras;
  - a company with no 10-K gives way to the next in its sector's order.
- **Company sets:** eval, dev and holdout are disjoint, and dev includes the old holdout.
- **Ingestion scorecard:**
  - a holdout run prints aggregates only;
  - `--ticker` on a holdout company is refused;
  - the warning prints when details are forced.
- **Sealed key:**
  - slices merge into one key, with one slice per ticker;
  - a holdout run grades against the key, or refuses when it is missing;
  - unclear cells are excluded and counted;
  - eval and dev runs behave exactly as before.

## Commits

Small commits, each reviewed by the user before it is made:
1. Snapshot, draw and the new company sets.
2. Ingestion scorecard hides holdout details.
3. Extraction scorecard reads the sealed key.

## Done when

- The 12 tickers are drawn and committed.
- Their 10-Ks are ingested.
- The aggregate Layer 0 result for the holdout is recorded in memory.
- The sealed-key path is built and tested, waiting for part B.

## Limits

- **Blindness rests on discipline.** The session writes the code that loads the sealed key. What keeps the holdout unseen is the gitignore, counts-only agent replies, and the rule that the session never opens `data/sealed/`. Nothing technically locks the files.
- **Hand-made filter.** The captive-finance list is the one filter a person chose. It is short, named, and each entry has a reason.
- **Snapshot age.** The snapshot reflects the index on one date. Later index changes do not affect the draw.

## Out of scope

- Correcting the eval set's answer key (part B).
- Any change to ingestion or extraction code.
- Scoring the holdout. That happens after part B builds its key, and again at the end of parts D and E.
