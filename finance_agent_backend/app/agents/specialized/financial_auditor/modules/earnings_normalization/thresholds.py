"""When non-core income or one-off adjustments become material."""

NON_OPERATING_TO_EBIT_THRESHOLD_PCT = 20.0
NORMALIZATION_TO_EBIT_THRESHOLD_PCT = 20.0
# An adjustment within 0.5% of the whole tax provision or non-operating subtotal is that subtotal, not a one-off.
SUBTOTAL_MATCH_TOLERANCE_RATIO = 0.005
# A fiscal year of 52 or 53 weeks ends a few days off the same date of another year.
YEAR_END_DRIFT_DAYS = 15
# An amount under 2% of a year's profit does not move the normal margin enough to be asked about.
CANDIDATE_SHARE_OF_PROFIT = 0.02
# A longer list hides the large items from the reader.
MAX_CANDIDATES = 40
