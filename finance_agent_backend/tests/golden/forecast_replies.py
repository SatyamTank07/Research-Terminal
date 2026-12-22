"""Canned Forecasting Analyst replies for the golden scenarios whose Item 7 is informative (AMZN FY2025, TSLA FY2025).

Chunk ids are real Item 7 chunks of those filings. The TSLA proposal is built to be changed by the screen: an
uncited margin recovery on a contracting trend is clamped, so the snapshot covers the clamp path and the write step's
view of it. Its CapEx override (21% of revenue) matches the cited guidance of more than $20 billion for 2026 on about
$98.6 billion of year-1 revenue.
"""

from typing import Any, Dict, Tuple

AMZN_CAPEX_CHUNK = "4a6a54b9-e8f1-424f-802a-8de657afbad6"
TSLA_CAPEX_CHUNK = "7a532a01-ef0f-4161-9766-0bdc527181b7"
TSLA_OUTLOOK_CHUNK = "c0e29a50-21b1-46d3-ba22-c7a35b2e9269"

FORECAST_REPLIES: Dict[Tuple[str, int], Dict[str, Any]] = {
    ("AMZN", 2025): {
        "revenue_growth_pct": [11.5, 10.5, 9.5, 8.5, 7.5],
        "operating_margin_pct": [11.5, 12.0, 12.5, 13.0, 13.5],
        "margin_citation_chunk_id": None,
        "evidence_chunk_ids": [AMZN_CAPEX_CHUNK],
    },
    ("TSLA", 2025): {
        "revenue_growth_pct": [4.0, 6.0, 7.0, 6.0, 5.0],
        "operating_margin_pct": [5.0, 5.5, 6.0, 6.5, 7.0],
        "capex_pct_of_revenue": 21.0,
        "capex_citation_chunk_id": TSLA_CAPEX_CHUNK,
        "evidence_chunk_ids": [TSLA_CAPEX_CHUNK, TSLA_OUTLOOK_CHUNK],
    },
}

FORECAST_WRITE_REPLIES: Dict[Tuple[str, int], Dict[str, Any]] = {
    ("AMZN", 2025): {
        "growth_rationale": (
            "Revenue growth starts at {forecast_revenue_growth_FY2026} in FY2026, just below the latest audited "
            "{baseline_revenue_growth}, and fades to {forecast_revenue_growth_FY2030} by FY2030 as the technology "
            "infrastructure build-out for AWS matures."
        ),
        "margin_rationale": (
            "Operating margin rises from the {baseline_operating_margin} base to {forecast_operating_margin_FY2030} "
            "by FY2030, continuing the expanding audited trend."
        ),
        "citations": [{"chunk_id": AMZN_CAPEX_CHUNK}],
    },
    ("TSLA", 2025): {
        "growth_rationale": (
            "Growth recovers from the latest audited decline as the AI and compute investments management plans for "
            "2026 come online, then fades toward terminal growth."
        ),
        "margin_rationale": (
            "Item 7 gives no forward-looking margin driver, so the margin path stays inside the contracting audited "
            "trend rather than recovering."
        ),
        "citations": [{"chunk_id": TSLA_CAPEX_CHUNK}],
    },
}
