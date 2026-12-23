"""Canned Report Answerer replies by (ticker, fiscal year), in slot form as the model writes them.

The Apple one also types a figure, which the screen must drop because the repair call gets no usable rewrite.
"""

ANSWER_REPLIES = {
    ("AAPL", 2025): {
        "answer": "Revenue was {revenue_FY2025} against {revenue_FY2024}, a change of {revenue_change_FY2025}. "
        "The operating margin was {operating_margin_FY2025}. Apple sold 999 million phones.",
        "missing": "unit sales",
    },
    ("TSLA", 2025): {"answer": "", "missing": "the outcome of the lawsuits"},
}
