# Extraction confidence and decision (layers 5–6) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Per the user's standing rule this plan describes changes, files and tests in words; it holds no code.

**Goal:** After the tagged extractor's resolver, ask one decision model per filing a choice question per picked field and year, flag low-confidence picks, let one strong LLM keep / switch / gap each flagged pick among printed options only, and measure it so the holdout reaches wrong ≤ 1% and correct ≥ 90.0%.

**Architecture:** Three auditor-owned steps under `financial_auditor/context/tagged/` (options → confidence → decision) plus a thin orchestrator, wired into `extract_tagged` behind a `layers` switch (4 = part D, 6 = with review). A gateway client for the evaluation API sits in `app/services/ai_gateway.py`. Calibration and the scorecard live under `evals/extraction/`, with every model answer cached on disk.

**Tech Stack:** Python 3.11, the Vercel AI Gateway (evaluation API for decision models, chat API through `shared/llm_call.complete_once` for the decision LLM), Jinja2 via `shared/prompts.render_prompt`, pytest (unittest-style classes) in the `finance_agent` container.

**Spec:** `docs/superpowers/specs/2026-12-16-extraction-confidence-design.md` (commit e867c85).

## Global Constraints

- Branch `feat/extraction-confidence` from main edbbce8; one reviewed commit per task (about 200–500 lines); one PR at the end.
- Part E changes the tagged extractor and the scorecard only: no Auditor wiring, no change to `extract.py`, `audit_inputs.py`, the answer key or ingestion.
- `layers` defaults to 4: every existing caller and test keeps part D's behaviour unchanged.
- The decision LLM chooses among printed options only and never computes a value; code verifies the choice is an option and re-runs the maths. A switch no maths check confirms is a gap.
- A failed confidence call keeps part D's picks, marked "confidence not run" in provenance; never turned into gaps.
- The decision model never sees our maths results, check names or statuses.
- One cut-off, set on eval only. No cut-off per field or per check kind.
- Field definitions follow `finance_agent_backend/evals/extraction/answer_key/README.md`; production code never reads files under `evals/`.
- No ticker, company name or company caption in any file under `financial_auditor/context/tagged/`, `.py` or `.j2`.
- Cost: every eval / calibration model answer is cached under `evals/.cache/decisions/` (already gitignored via `evals/.cache/`); re-runs call only what changed. Production calls are not cached. Tell the user before any run expected to cost more than a few dollars.
- Holdout: never open `data/sealed/`; the holdout runs once, at the end (Task 7), after asking the user, aggregate counts only. A miss is reported, never fixed from holdout details.
- Tests run inside the container: `MSYS_NO_PATHCONV=1 docker exec -w /app finance_agent python -m pytest <path> -q`. Long eval runs: `python -u`, no pipe into grep or tail.
- The gateway key comes from the container's environment (`VERCEL_AI_GATEWAY_API_KEY`); never echo it.

## Review Focus

1. **A filing's statement text larger than the chosen model's window** (a long cash flow statement in a 32k model): the call is not attempted or fails cleanly; every pick of that filing is "confidence not run", no exception. Pinned in Task 4.
2. **Answers keyed by option id, not position**: the model may return options reordered, omit some, add unknown ids or give probabilities that do not sum to 1; our pick's probability is read by id, a missing pick reads as 0 (flagged), unknown ids are ignored. Pinned in Task 1 and Task 4.
3. **A pick with no alternative** (no rejected candidate, no neighbour: the top line of a short statement): the question still has our pick and "none of these"; "none" winning flags it. Pinned in Task 2.
4. **Two printed rows with the same value** (a subtotal equal to its only child): they merge into one option carrying both labels; a decision "switch" to the option equal to our pick is a keep, not a switch. Pinned in Task 2 and Task 5.
5. **Several switches in one filing that only confirm each other** (two flagged fields switched together so the identity between them holds): switched values are re-checked together, and like backup values a switched value is confirmed only by a check whose other terms are unswitched picks. Pinned in Task 5.

---

### Task 1: Gateway client for decision models

**Files:**
- Modify: `finance_agent_backend/app/services/ai_gateway.py`
- Test: `finance_agent_backend/tests/test_ai_gateway.py` (extend)

**Interfaces:**
- Consumes: `_gateway_kwargs()` (base URL and key) already in `ai_gateway.py`.
- Produces:
  - `ChoiceQuestion`: `id` (str), `prompt` (str), `options` (ordered list of `(option_id, text)`).
  - `ChoiceAnswer`: `question_id`, `probabilities` (option_id → float), `top` (option_id or None).
  - `DecisionError` (exception): the call failed, timed out or the response could not be read.
  - `evaluate_choices(model, shared_text, questions, *, cache_dir=None, timeout=...)` → mapping question_id → `ChoiceAnswer`. Raises `DecisionError` on failure. With `cache_dir`, the answer is read from / written to a file named by a hash of (model, shared_text, questions).
  - `DecisionClient` protocol (callable with the same signature) so tests and evals pass a fake.

- [ ] **Step 1: Read the evaluation API.** Read the gateway docs for "evaluation" models (`supported_specifications: v4`): the endpoint path, how shared text and typed choice questions are sent, how per-option probabilities come back, the per-call question limit, error shapes. Record the findings as a module docstring note. ⏸ If the API cannot return a probability per option of a choice question, stop and tell the user: the design depends on it.
- [ ] **Step 2: Write the failing tests** (`EvaluateChoicesTests`, HTTP stubbed, no network):
  - request carries the model id, the shared text and every question with its option ids in order;
  - a response is read into `ChoiceAnswer`s keyed by question id; probabilities read by option id; `top` is the highest-probability option;
  - unknown option ids are dropped; a question absent from the response is absent from the result (callers treat absence as flagged);
  - HTTP error, timeout, malformed JSON → `DecisionError`;
  - with `cache_dir`: second call with the same inputs makes no HTTP request; a changed question makes one;
  - the API key never appears in an error message.
- [ ] **Step 3: Run them and see them fail** (names missing).
- [ ] **Step 4: Implement** the dataclasses, the error, the cache and `evaluate_choices` over the gateway's evaluation endpoint (plain HTTP with the gateway key; no LangChain, since these are not chat models).
- [ ] **Step 5: Run the tests and see them pass.**
- [ ] **Step 6: One real call.** Inside the container, a single call to `typesafe-ai/jev-1.14.0` with a two-option toy question; confirm probabilities come back. Cost is a fraction of a cent. Do not commit any script for it.
- [ ] **Step 7: Stage for review, commit after the user's OK** — message along the lines of "feat(gateway): client for decision models' choice questions".

---

### Task 2: Options builder and field definitions

**Files:**
- Create: `finance_agent_backend/app/agents/specialized/financial_auditor/context/tagged/options.py`
- Create: `finance_agent_backend/app/agents/specialized/financial_auditor/context/tagged/definitions.py`
- Test: `finance_agent_backend/tests/financial_auditor/context/tagged/test_options.py`

**Interfaces:**
- Consumes: `FieldResult`, `Status` (`tagged/resolve.py`); `Candidate` (`tagged/roles.py`); `FilingTree`, `Role`, `Line`, `TreeFact` (`app/services/statement_tree.py`); `FIELD_ROLES` (`tagged/fields.py`); `tolerance` (`tagged/maths.py`); test trees from `tests/financial_auditor/context/tagged/trees.py` (`make_tree`).
- Produces:
  - `Option`: `id` (short stable string, e.g. "a", "b"…), `value` (float), `labels` (tuple of printed labels, merged rows keep all), `candidate` (the `Candidate` behind it, or None for "none of these"), `is_ours` (bool), `is_none` (bool).
  - `FieldOptions`: `field`, `period`, `options` (ordered), `ours_id`.
  - `build_options(tree, results)` → mapping `(field, period)` → `FieldOptions`, only for results with status PICKED.
  - `NEIGHBOURS = 2` (rows above and below).
  - `FIELD_DEFINITIONS`: field name → one or two sentences in plain accounting words (no company names), written from the answer-key README rules (e.g. debt excludes leases; interest = debt interest only; D&A = the cash-flow add-back; operating cash flow = continuing operations subtotal when discontinued operations are printed apart).

- [ ] **Step 1: Write the failing tests** (`BuildOptionsTests`, `FieldDefinitionsTests`, synthetic trees only):
  - our pick, every rejected candidate and up to two rows above and below our line under the same parent appear, in statement order, plus a final "none of these";
  - neighbours stop at the parent's boundary (a row from another section never appears);
  - options with equal values within rounding merge into one, keeping every label; if one of them is ours, the merged option is ours;
  - a pick whose line has no siblings and no rejected candidates gets exactly two options: ours and "none" (Review Focus 3);
  - gap, "not reported" and maths-broken results get no entry;
  - a pick from a sum or derivation (no single printed row) uses its reason text as label and still gets neighbours of its first fact's line;
  - option ids are stable for the same input;
  - `FIELD_DEFINITIONS` has exactly the keys of `FIELD_ROLES`, every value non-empty.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement** `options.py` (walk the statement role's parent of our line, take siblings by presentation order, read their value at the period, merge equal values with `tolerance`) and `definitions.py`.
- [ ] **Step 4: Run the tests and see them pass**, plus the existing tagged suite and the no-company guard (it globs every `.py` in `tagged/`, so the new files are covered).
- [ ] **Step 5: Stage for review, commit after the user's OK** — "feat(auditor): choice options and field definitions for tagged picks".

---

### Task 3: Calibration question set and the count of wrong examples

**Files:**
- Create: `finance_agent_backend/evals/extraction/calibration_set.py`
- Test: `finance_agent_backend/tests/evals/extraction/test_calibration_set.py`

**Interfaces:**
- Consumes: `build_options`, `FieldOptions`, `Option` (Task 2); `resolve_filing`, `backup_candidates`, `load_tree`, `year_of_period` (tagged package, as `extract_tagged` uses them); `key_cells` (`evals/extraction/answer_key.py`); `names_extraction` (`evals/extraction/filing_check.py`) and its `field_provenance[...]["labels"]`; the eval / dev sets from `evals/ingest_eval_set.py`; the field mapping between graded key fields and `FIELD_ROLES` names already used by `filing_check.py`.
- Produces:
  - `Example`: ticker, fiscal year, filing year, field, period, `FieldOptions` with `ours_id` set for this example, `right` (bool), `kind` ("pick" | "rejected" | "names").
  - `build_examples(ticker, fiscal_year, seed=20261216)` → list of `Example` for one filing.
  - `build_set(which: "eval" | "dev")` → all examples, with counts by kind and field.
  - CLI: `python -m evals.extraction.calibration_set [--dev]` prints the counts only (never values).

- [ ] **Step 1: Write the failing tests** (`CalibrationSetTests`, synthetic tree + a hand-made key slice, no DB):
  - a tagged pick matching the key → one right example ("pick");
  - each rejected candidate whose value differs from the key, on a field whose pick matches the key → one wrong example ("rejected"), with `ours_id` pointing at that candidate and the key's value still among the options;
  - a names-extractor value that is wrong against the key, on a field whose tagged pick matches the key → one wrong example ("names"), its value added as an option labelled with the names extractor's row label; no label → skipped and counted;
  - a field whose tagged pick does not match the key (or is a gap) → no example (the right answer must be among the options);
  - a wrong example never has the key's value as "ours";
  - option order is shuffled with the seed: same seed → same order, "ours" not always first across a set of examples.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement** `calibration_set.py`.
- [ ] **Step 4: Run the tests and see them pass.**
- [ ] **Step 5: Count.** Run the CLI on eval and on dev (no model calls). Record counts by kind in memory. ⏸ If eval has fewer than about 100 wrong examples, stop and ask the user (one option to offer: add neighbouring rows as "ours" for wrong examples, which the user has not agreed to).
- [ ] **Step 6: Stage for review, commit after the user's OK** — "feat(evals): calibration question set for extraction confidence".

---

### Task 4: Confidence step, calibration report, model comparison

**Files:**
- Create: `finance_agent_backend/app/agents/specialized/financial_auditor/context/tagged/confidence.py`
- Create: `finance_agent_backend/evals/extraction/calibration.py`
- Modify: `finance_agent_backend/app/config.py` (three settings)
- Create (output): `finance_agent_backend/evals/baselines/confidence.json`
- Test: `finance_agent_backend/tests/financial_auditor/context/tagged/test_confidence.py`, `finance_agent_backend/tests/evals/extraction/test_calibration.py`

**Interfaces:**
- Consumes: `evaluate_choices`, `ChoiceQuestion`, `ChoiceAnswer`, `DecisionError`, `DecisionClient` (Task 1); `FieldOptions`, `FIELD_DEFINITIONS` (Task 2); `Example`, `build_set` (Task 3); `FilingTree.statement_tables` (printed statement markdown per kind).
- Produces:
  - Settings: `EXTRACTION_CONFIDENCE_MODEL` (pinned id), `EXTRACTION_CONFIDENCE_CUTOFF` (float), `EXTRACTION_DECISION_MODEL` (filled in Task 5); each overridable by environment.
  - `shared_text(tree)` → the three statements as printed (statement markdown, best chunk per kind) plus the definitions of the fields asked.
  - `questions_for(options_by_field)` → list of `ChoiceQuestion` (one per field and period; prompt = field name, year and definition; options = labels with values).
  - `Confidence`: `probability` (of ours, 0 when missing), `top` (option id or None), `flagged` (bool), `reason` ("below cut-off" | "top option is another" | "no answer"), `ran` (bool).
  - `score_filing(tree, options_by_field, *, client, model, cutoff, cache_dir=None)` → mapping `(field, period)` → `Confidence`. On `DecisionError` or text too large for the model: every entry `ran=False`, not flagged.
  - `calibration.py` CLI: `python -m evals.extraction.calibration [--models ...] [--dev]` runs the set through each model (cached), prints per model: share of wrong examples flagged and share of right flagged at the chosen cut-off, a five-bin predicted-vs-actual table, the cut-off; `--save` writes `confidence.json` (model id, cut-off, metrics).

- [ ] **Step 1: Write the failing tests** (fake client, no network):
  - `confidence`: one question per option set; shared text contains each statement once and never a status, reason or check name; probability read by option id; missing answer → probability 0, flagged "no answer"; top ≠ ours → flagged even above the cut-off; ours above cut-off and top → not flagged; `DecisionError` → all `ran=False`, none flagged; text over a stated window → no call made, all `ran=False` (Review Focus 1, 2);
  - `calibration`: cut-off = the lowest value at which at least 90% of wrong examples are flagged (hand-made probabilities); the right-flagged share at that cut-off; bins add up to the example count; a model whose call fails is reported as failed, not scored.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement** `confidence.py`, `calibration.py` and the settings (model and cut-off placeholders replaced in Step 6).
- [ ] **Step 4: Run the tests and see them pass.**
- [ ] **Step 5: Compare the four models on eval** (cached under `evals/.cache/decisions/`): `typesafe-ai/jev-1.14.0`, `google/gemini-decision-2`, `openai/gpt-6-luna-decisions`, `microsoft/decision-1.1`, all with the same shared text. Expected cost about $0.50. Winner = the fewest right examples flagged at the 90%-of-wrong cut-off; reliability and cost break ties. Then run the winner on dev and report the same numbers.
- [ ] **Step 6:** ⏸ Show the user the comparison table, the proposed model and cut-off. After the OK: pin them in `config.py`, save `confidence.json`, record in memory.
- [ ] **Step 7: Stage for review, commit after the user's OK** — "feat(auditor): confidence step for tagged picks, calibrated on the eval key".

---

### Task 5: Decision step and strong-model comparison

**Files:**
- Create: `finance_agent_backend/app/agents/specialized/financial_auditor/context/tagged/decide.py`
- Create: `finance_agent_backend/app/agents/specialized/financial_auditor/context/tagged/decide.j2`
- Modify: `finance_agent_backend/evals/extraction/calibration.py` (`--decision` comparison)
- Modify: `finance_agent_backend/app/config.py` (`EXTRACTION_DECISION_MODEL`)
- Modify: `finance_agent_backend/tests/financial_auditor/context/tagged/test_no_company_rules.py` (also scan `*.j2` in `tagged/`)
- Test: `finance_agent_backend/tests/financial_auditor/context/tagged/test_decide.py`

**Interfaces:**
- Consumes: `FieldOptions`, `Option` (Task 2); `Confidence` (Task 4); `complete_once` (`app/agents/shared/llm_call.py`, `json_mode=True`); `render_prompt("financial_auditor", "context/tagged/decide.j2", ...)`; `identity_checks`, `calculation_checks`, `helper_values`, `CheckResult` (`tagged/maths.py`); `FieldResult`, `Status` (`tagged/resolve.py`).
- Produces:
  - `Decision`: `action` ("keep" | "switch" | "gap"), `option_id` (for switch), `reason` (text from the LLM, for provenance only).
  - `decision_prompt(shared_text, flagged)` → the user prompt (each flagged field: definition, options with ids, labels and values; answer format: JSON per field with action and option id).
  - `read_decisions(reply, flagged)` → mapping `(field, period)` → `Decision`; anything unreadable, missing or naming an unknown option → "gap".
  - `apply_decisions(tree, period_results, decisions, options)` → updated `FieldResult`s: keep leaves the pick; switch to the option equal to ours is a keep (Review Focus 4); a real switch sets the value and chosen candidate, then all switches of the period are re-checked together with the unswitched picks; a switched value is confirmed only by a held check whose other terms are unswitched (Review Focus 5); unconfirmed → gap; gap → gap. New status `Status.GAP_LOW_CONFIDENCE` ("gap: low confidence") with the reason.
  - `decide_filing(tree, results, options, confidences, *, llm=complete_once, model)` → updated results. LLM failure → every flagged pick becomes a gap with reason "decision not run".

- [ ] **Step 1: Write the failing tests** (fake LLM, synthetic trees):
  - prompt lists only flagged fields, every option id, and no maths result, status or check name;
  - reading: keep / switch / gap per field; unknown option id → gap; missing field → gap; non-JSON → all gaps;
  - switch to an option equal to ours → keep;
  - switch whose value makes a held identity with unswitched picks → picked, reason names the decision and the check;
  - switch that no check confirms → "gap: low confidence";
  - two switches that only confirm each other → both gaps (Review Focus 5);
  - LLM raises → every flagged pick a gap, "decision not run"; unflagged picks untouched;
  - the guard test's file list now includes `decide.j2` (assert it is in the scanned files).
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement** `decide.py`, `decide.j2` (system-free user prompt in plain words: choose among printed options, never compute; "gap" when unsure) and the `Status` addition.
- [ ] **Step 4: Run the tests and see them pass**, plus the whole tagged suite.
- [ ] **Step 5: Compare two strong models on eval's flagged examples** (right and wrong, from the Task 4 winner and cut-off; cached): proposed candidates `anthropic/claude-sonnet-5.5` and `openai/gpt-6.2-sol` (both about $2 / $10 per million in / out). If a candidate rejects `json_mode`, read JSON from plain text for that candidate instead (same reader). Score per model: right kept; right switched to a wrong value (worst, weighted heaviest); wrong switched to the key value; wrong kept; right lost to gap. Expected cost a few dollars; tell the user first if the flagged count makes it more.
- [ ] **Step 6:** ⏸ Show the user the table and the proposed model. After the OK: pin `EXTRACTION_DECISION_MODEL`, record in memory.
- [ ] **Step 7: Stage for review, commit after the user's OK** — "feat(auditor): decision step keeps, switches or gaps low-confidence tagged picks".

---

### Task 6: Wiring, scorecard `--layers`, eval and dev results, baseline

**Files:**
- Create: `finance_agent_backend/app/agents/specialized/financial_auditor/context/tagged/review.py`
- Modify: `finance_agent_backend/app/agents/specialized/financial_auditor/context/tagged/__init__.py` (`extract_tagged(..., layers=4, client=None, llm=None, cache_dir=None)`)
- Modify: `finance_agent_backend/app/agents/specialized/financial_auditor/context/tagged/resolve.py` (`FieldResult` gains `review`: confidence, flag reason, decision, ran)
- Modify: `finance_agent_backend/app/agents/specialized/financial_auditor/context/tagged/adapter.py` (`_provenance` adds `confidence`, `flag`, `decision`, `confidence_ran`)
- Modify: `finance_agent_backend/evals/extraction/scorecard.py`, `filing_check.py`, `baseline.py` (`--layers 4|6`; new baseline path)
- Create (output): `finance_agent_backend/evals/baselines/extraction_tagged_l6.json`
- Test: `finance_agent_backend/tests/financial_auditor/context/tagged/test_review.py`; extend `tests/financial_auditor/context/tagged/test_adapter.py` and `tests/evals/extraction/` scorecard tests

**Interfaces:**
- Consumes: `build_options` (Task 2), `score_filing` (Task 4), `decide_filing` (Task 5), settings from Tasks 4–5.
- Produces:
  - `review_filing(tree, results, *, client, llm, cache_dir=None)` → updated results: options → confidence → decision on flagged picks only; a confidence failure leaves part D's picks with `ran=False`.
  - `extract_tagged(..., layers=6)` runs `review_filing` on each filing's results before placing them; `layers=4` is byte-for-byte part D.
  - Scorecard: `--layers 4|6` (only with `--extractor tagged`); at 6 it passes `evals/.cache/decisions/` as cache and prints the extra tallies: flagged, kept / switched / gapped, switches right vs wrong against the key, gaps added, "confidence not run"; baseline `extraction_tagged_l6.json`.

- [ ] **Step 1: Write the failing tests:**
  - `review`: flagged picks go to the decision, unflagged stay; failed confidence → picks kept with `ran=False`; gaps and "not reported" pass through untouched;
  - `extract_tagged(layers=4)` result equals today's on a synthetic tree; `layers=6` with fakes records confidence and decision in provenance;
  - adapter: provenance has the four new keys at layer 6, none at layer 4;
  - scorecard: `--layers 6` refused without `--extractor tagged`; tallies count from provenance; baseline path per layers.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests and see them pass.**
- [ ] **Step 5: Eval and dev.** `scorecard --extractor tagged --layers 6` on eval, then `--dev` (cached calls). Pass on dev: correct falls by 2 points or less versus layers 4 (96.7 → at least 94.7), wrong stays 0.0. Save `extraction_tagged_l6.json`. Record results in memory.
- [ ] **Step 6: Full suite**: only the 12 known failures on main may fail.
- [ ] **Step 7: Stage for review, commit after the user's OK** — "feat(auditor): tagged extraction runs confidence and decision behind layers=6; scorecard --layers".

---

### Task 7: Holdout run (once), memory, PR

**Files:**
- Modify: memory notes only (no code).

- [ ] **Step 1:** ⏸ Ask the user to run the holdout once.
- [ ] **Step 2:** After the OK: `scorecard --extractor tagged --layers 6 --holdout`, aggregate only (no `--show-holdout-details`). Report correct / wrong / gap against the targets (wrong ≤ 1%, correct ≥ 90.0%) and against layers 4 (92.0 / 3.3 / 4.7). A miss is reported, not fixed from holdout details.
- [ ] **Step 3:** Record the aggregate result and what the Auditor-switch PR inherits in memory.
- [ ] **Step 4:** Final whole-branch review (fresh reviewer, most capable model); fix what it finds with a commit per fix after the user's OK.
- [ ] **Step 5:** ⏸ Ask before push and PR. PR title and body describe only the change; body ends with the attribution line.
