# Tagged-fact store: every iXBRL number of a 10-K, kept with its place in the filing

**Goal.** Ingestion keeps every tagged number of a filing as a fact: concept, period, dimensions, unit, scale, sign, the
value, and where it sits (the table chunk and its printed row label). It also keeps the filing's own calculation and
presentation linkbases. Existing filings get their facts from the stored .htm without re-chunking or re-embedding. This is
the store the tag, position and maths layers of the extraction redesign read from; it changes no extraction yet.

**Decisions this rests on (user, 2026-12-15).** Our own lxml reader, no Arelle; it is verified against SEC companyfacts
per accession. Backfill from the stored .htm (no re-chunk, no re-embed); new ingestions save facts. Linkbase downloads use
the user's SEC User-Agent, set by the user in `.env`; ask before every download run.

**Why a fact keeps its table and row.** A concept alone is ambiguous (WMT tags net sales and total revenues with two
concepts; CVX's DebtCurrent is a note figure, not the balance-sheet line). Where the number is printed (which statement,
which row) is what lets later layers pick the right tag per field without company-specific rules.

---

## Task 1: the fact reader

New module `app/services/ingestion/ixbrl_facts.py`, pure (HTML in, facts out, no DB).

- Reads the hidden header: contexts (entity, instant or start/end period, explicit and typed dimension members) and
  units (a measure, or a numerator over a denominator, e.g. USD per share).
- Reads every `ix:nonFraction`: concept, context, unit, decimals, scale, sign (`sign="-"`), format (dot- and
  comma-decimal numbers, `fixed-zero` / zero-dash, nil), and its value scaled and signed. A nested tag (one number tagged
  with two concepts) gives one fact per tag. Hidden facts (inside `ix:hidden`) are kept and marked hidden.
- Where it sits: the position of its enclosing table among the document's tables (the same order the parser uses), and
  the table row's printed label (the first non-numeric cell of its row). Facts outside a table have neither.
- Formats it cannot read are counted, never guessed.

Tests (synthetic HTML): scale and sign, the zero-dash format, nested tags, a dimensioned context, a per-share unit, a
hidden fact, a fact in text, the row label, an unknown format counted.

## Task 2: the reader checked against SEC companyfacts

New eval `evals/facts/reader_check.py`: for each ingested eval and dev filing (companyfacts cached), every
non-dimensional fact SEC lists for that accession must be found by our reader with the same concept, period and value
(and the reverse: our non-dimensional facts that SEC lists). Prints match rates per filing and the misses by kind. No
download: filings whose SEC file is not cached are listed as not checked. Expected: at or near 100%; every miss
explained before moving on.

## Task 3: the store

`app/models.py`: two new tables, created by `create_all`.
- `filing_facts`: document (cascade delete), chunk (nullable, set null), concept, context id, period start / end,
  dimensions (JSONB, empty for none), unit, decimals, scale, value, the printed text, hidden flag, table position, row
  label.
- `filing_linkbase_arcs`: document, kind (calculation / presentation), role (the statement or note), parent concept,
  child concept, order, weight (calculation), preferred label (presentation).
- `documents.accession` (idempotent ALTER in `init_db`), so linkbases and SEC checks find the filing.

Tests: the tables are created, delete cascades with the document.

## Task 4: new ingestions save facts

The parser reads the facts once per filing (Task 1) and tags each table event with its table position; the chunker
puts the table position into the table chunk's metadata; the pipeline saves the facts after the chunks, linking each
fact to the chunk with its table position. Narrative and hidden facts have no chunk. Tests on a small synthetic filing:
facts saved, the statement facts point to their table chunk, row labels kept.

## Task 5: backfill for stored filings

New command `python -m app.services.ingestion.backfill_facts [--ticker T]`: for each stored 10-K, re-parse the stored
.htm (no LLM, no embedding), match each parsed table to its stored table chunk by content in reading order, and save
the facts (replacing any earlier facts of that document, so it can be re-run). A table that matches no stored chunk keeps
its facts without a chunk and is counted. Prints per filing: facts, facts in tables, tables matched / unmatched.
Run on all 71 stored filings; holdout filings print counts only.

## Task 6: linkbases (asks the user before running)

New `app/services/ingestion/linkbases.py`: finds the filing's `_cal.xml` and `_pre.xml` in its EDGAR folder (by
accession), saves them next to the .htm, and parses the arcs (calculation: parent, child, weight, order, role;
presentation: parent, child, order, preferred label, role) into `filing_linkbase_arcs`. The download uses
`SEC_USER_AGENT` from the container env and is run only after the user says yes. Tests on small synthetic linkbase
files. Then one backfill run for all stored filings (asked first), printing arcs per filing.

## Task 7: a fact-store scorecard

`evals/facts/scorecard.py`: per filing, reader match rate vs companyfacts (Task 2), share of facts linked to a chunk,
share of statement tables with facts, linkbase arcs found; a saved baseline. Results to memory; then the PR.

---

Commits: one per task after tests pass. Model use: Sonnet for any mechanical fan-out (e.g. explaining reader misses per
filing), Opus only where an agent judges correctness.
