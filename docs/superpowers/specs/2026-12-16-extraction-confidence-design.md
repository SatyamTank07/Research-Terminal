# Extraction confidence and decision: layers 5–6

Date: 2026-12-16. Status: design agreed in conversation, waiting for review of this spec.

## Why

Part D's tagged extractor reads the Auditor's fields from the filing's own iXBRL facts, checked by position and maths. Scored against the reviewed answer key (correct / wrong / gap):

| Set | Correct | Wrong | Gap |
|---|---|---|---|
| Eval | 98.1 | 0.0 | 1.9 |
| Dev | 96.7 | 0.0 | 3.3 |
| Holdout (run once) | 92.0 | 3.3 | 4.7 |

The holdout's wrong values (about 9 of 276 cells, 6 in working capital) are mistakes on filings the rules were never developed on. Nothing in layers 1–4 flags them: they passed the maths or no check could test them. A wrong debt or D&A figure flows into the DCF and moves fair value unseen; a gap is visible and the Auditor's transcription fallback fills it. So a wrong value costs far more than a gap.

Goal, in the user's words: extract as accurately as possible, and never give false confidence. Every number is either right or a visible gap.

This is part E of five:

| Part | What | State |
|---|---|---|
| A | New holdout, drawn and ingested blind | merged (PR #35) |
| B | Reviewed answer key (frozen eval/dev key, sealed holdout key) | merged (PR #36) |
| C | Tagged-fact store: `filing_facts`, `filing_linkbase_arcs` | merged (PR #37) |
| D | Layers 1–4: tags → position → maths → backup | merged (PR #38) |
| **E** | **Layers 5–6: confidence call and decision rule** | this spec |

The Auditor switch to the tagged extractor is its own PR after part E.

## Decisions

| Question | Decision |
|---|---|
| Main job of part E | Catch wrong values. Gaps may stay about where they are |
| Auditor switch | Separate PR after part E. Part E changes the extractor and the scorecard only |
| Existing gaps | Not filled by an LLM. They stay gaps for the Auditor's transcription fallback |
| Calibration wrong examples | The resolver's rejected candidates plus the names extractor's real wrong values. No made-up errors (×1000, sign flips): too easy, they flatter the model |
| Question shape | One choice question per field and year, with neighbouring rows as options |
| Targets (holdout) | Wrong at most 1% (about 2–3 of 276 cells) and correct at least 90.0% |
| Confidence call fails | Part D's picks stay, marked "confidence not run"; counted by the scorecard; never turned into gaps |

### Why a choice question

A yes/no question ("is 9,175 the receivables?") shows the model no alternative, so a plausible wrong number looks as believable as the right one. A choice among the pick, the rejected candidates and the neighbouring printed rows is how an analyst checks a number: against the lines next to it. It also uses the rejected candidates directly, the same kind of near-miss the calibration set is made of. Asking only about picks no maths check could test is cheaper but blind: a wrong receivables pick can pass the current-assets sum when the remainder sits in "other current assets".

### Why the LLM is not the final judge

Decision models return probabilities per answer, but probabilities are trusted only after calibration on our own key. The strong decision LLM chooses among printed options only and never computes a value; code verifies its choice is printed and re-runs the maths (the AGENTS.md rule: LLMs choose inputs, never compute final numbers; the same pattern as `screen_cited_corrections`).

## Design

### 1. Units

All three run after the resolver, per filing, on the `FieldResult`s part D produces. Results that are gaps or "not reported" are left untouched.

| Unit | Place | Job |
|---|---|---|
| Options | `financial_auditor/context/tagged/options.py` (code only) | For every picked (field, year): our pick, the resolver's rejected candidates, the nearest two printed rows above and below it under the same parent in the statement tree, and "none of these". Options equal within rounding merge. Each option carries its printed label and value |
| Confidence | `tagged/confidence.py` | One decision-model call per filing. Shared text: the three statements as printed, plus the field definitions from `evals/extraction/answer_key/README.md`. Never our maths results. One choice question per picked (field, year), about 90 per filing (the models take up to 1,000). Returns, per question, the probability of our pick and the top option |
| Decision | `tagged/decide.py`, prompt template in the Auditor folder | One strong-LLM call per filing, only for flagged picks. Per flagged pick: keep, switch to another option, or gap |
| Gateway client | `app/services/ai_gateway.py` | A small function for the gateway's evaluation API (decision models are not chat models), with a fake for tests |

**Flag rule.** A pick is flagged when the probability of our pick is below one cut-off, or the model's top option is not ours.

**Decision checks (code).**

- A chosen value must be one of the printed options; anything else is a gap.
- A switch re-runs the resolver's maths checks with the new value. If no check confirms it, the field is a gap (the conservative backup rule of part D).
- A missing or unreadable answer is a gap.

**Output.** The same `ExtractionResult` as part D. Each field's `field_provenance` also records its confidence, the flag reason and the decision, so a gap can say why it is a gap.

**Cost.** About 10–20k input tokens per filing for the decision model (all candidates bill only input, about $0.04–0.10 per million), one strong-LLM call per filing with flags.

### 2. Calibration

**Question set** (eval and dev, where the key is known):

- Right examples: every tagged pick that matches the key (about 1,330).
- Wrong examples, the same question with "our pick" set to a wrong value:
  - (a) a rejected candidate whose value differs from the key (the key's value stays among the options);
  - (b) a real wrong value of the names extractor, added as an option with the printed row it came from.
- Right and wrong examples share one question format. Option order is shuffled with a fixed seed, so our pick is not always first.
- The wrong examples are counted first. Fewer than about 100: stop and ask the user, since a cut-off from fewer is unreliable.

**Decision-model comparison.** `typesafe-ai/jev-1.14.0`, `google/gemini-decision-2`, `openai/gpt-6-luna-decisions`, `microsoft/decision-1.1`, all on the gateway and all given the same text (the three statements, which fit the smallest 32k window). Measured on eval:

- share of wrong examples flagged, at the share of right ones we can afford to flag;
- reliability: does a probability of 0.9 mean right about 90% of the time.

The best model wins; cost breaks a tie. The exact version is pinned.

**Cut-off.** One number, set on eval only: the lowest cut-off that flags at least 90% of the wrong examples. No cut-off per field or per check kind (too few examples to fit them). Checked on dev with the decision LLM in the loop: wrong examples kept, right values lost to gaps. It passes when dev's correct falls by 2 points or less (the budget the 92.0 → 90.0 target allows).

**Strong decision model.** Two candidates compared on eval's flagged picks: keeps, switches to the right value, switches to a wrong value (weighted heaviest), gives up. The cheaper wins a tie.

**Cost discipline.** Every model answer is cached on disk (gitignored), so re-runs call only what changed. Expected total: about $0.50 for the decision-model comparison and a few dollars for the strong-model comparison.

### 3. Evals and testing

**Scorecard.** `--extractor tagged` gets `--layers 4|6`: 4 is part D, 6 adds confidence and decision. Same filings, same correct / wrong / gap. Extra tallies at 6: flagged picks; decisions kept / switched / gapped; switches right vs wrong; gaps added by the decision; "confidence not run". New baseline `evals/baselines/extraction_tagged_l6.json`; part D's baseline stays.

**Calibration report.** `evals/extraction/calibration.py` builds the question set, runs the models (cached) and prints per model: wrong flagged, right flagged, a predicted-vs-actual reliability table and the chosen cut-off. Saves `evals/baselines/confidence.json` (model id, cut-off, metrics). The code reads the model and cut-off from config, not from this file.

**Unit tests** (fake client; no database, no real calls):

- options: neighbours from a small tree, equal values merged, "none" always present, gaps and "not reported" skipped;
- confidence: response read into our pick's probability and the top option; a missing answer flags; an unreadable response flags every pick;
- decision: keep, switch and gap; a switch to an unprinted value is refused; a switch that breaks the maths is a gap; an unreadable answer is a gap;
- question set: a wrong example never has the key's value as "our pick"; the shuffle is the same every run;
- failure: a failed confidence call keeps part D's picks marked "confidence not run";
- guard: the existing "no ticker, no company caption" test also covers the new files.

**Discipline.** Develop on eval, check on dev. The holdout runs once, at the end, with the user's OK, aggregate counts only. A miss is reported, never fixed from holdout details.

### 4. Delivery

Branch `feat/extraction-confidence` from main (edbbce8, PR #38 merged). Implementation plan first (in words, no code); the user picks the execution method and commit policy. One reviewed commit per task, about 200–500 lines. Ask points marked ⏸.

1. Gateway client for decision models: read the evaluation API docs, add the client and its fake, one real call (a fraction of a cent).
2. Options builder and its tests.
3. Question set and count of wrong examples. ⏸ if fewer than about 100.
4. Confidence step, calibration report, four-model comparison (cached). ⏸ results, proposed model and cut-off before pinning.
5. Decision step and strong-model comparison. ⏸ the user confirms the model.
6. Scorecard `--layers`, tallies, eval and dev results, `extraction_tagged_l6.json`. Full suite: only the 12 known failures on main.
7. ⏸ Holdout once, aggregate only. ⏸ push and PR.

## Out of scope

- The Auditor switch, with the issues it inherits: CVX's empty audit window (no operating income line), debt gaps defaulting to 0.0 in `audit_inputs`, golden and report test drift.
- Filling existing gaps with an LLM.
- XBRL US DQC rules.
