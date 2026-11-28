"""Limits for reading the filing's legal proceedings: when Item 3 carries the detail itself, which statement-note
chunks are about litigation, and how much of them the judge reads."""

ITEM3_MIN_CHARS = 600
NOTE_MIN_TERM_HITS = 10
NOTE_MIN_TERMS_PER_1K_CHARS = 4.0
LEGAL_CHAR_BUDGET = 24_000
