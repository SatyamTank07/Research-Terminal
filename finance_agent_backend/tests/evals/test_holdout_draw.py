"""The holdout draw: who is eligible, and a seeded draw of one company per sector plus 3 extras."""

import random
import unittest

from evals.holdout_draw import CAPTIVE_FINANCE, EXCLUDED_SECTORS, SEED, Listed, draw, eligible

DRAWN_SECTORS = (
    "Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Health Care", "Industrials",
    "Information Technology", "Materials", "Utilities",
)


def _companies(per_sector: int = 3) -> list:
    """`per_sector` companies in each drawn sector, one per CIK, tickers like IND0, CONSTA0 (3 letters per word)."""
    companies, cik = [], 1
    for sector in DRAWN_SECTORS:
        prefix = "".join(word[:3] for word in sector.split()).upper()
        for i in range(per_sector):
            companies.append(Listed(f"{prefix}{i}", f"{sector} {i}", sector, cik))
            cik += 1
    return companies


def _always(_ticker: str) -> bool:
    return True


class EligibleTests(unittest.TestCase):
    def test_financials_and_real_estate_are_never_eligible(self):
        companies = _companies(1) + [Listed("BANK", "A bank", "Financials", 900), Listed("REIT", "A REIT", "Real Estate", 901)]

        tickers = {c.ticker for c in eligible(companies, set())}

        self.assertNotIn("BANK", tickers)
        self.assertNotIn("REIT", tickers)
        self.assertEqual(EXCLUDED_SECTORS, {"Financials", "Real Estate"})

    def test_a_company_already_in_our_sets_is_never_eligible(self):
        companies = _companies(1)

        tickers = {c.ticker for c in eligible(companies, {"IND0", "ENE0"})}

        self.assertNotIn("IND0", tickers)
        self.assertNotIn("ENE0", tickers)
        self.assertIn("UTI0", tickers)

    def test_share_classes_of_one_company_count_once(self):
        companies = [Listed("GOOGL", "Alphabet A", "Communication Services", 7), Listed("GOOG", "Alphabet C", "Communication Services", 7)]

        self.assertEqual([c.ticker for c in eligible(companies, set())], ["GOOG"])

    def test_a_used_share_class_rules_out_its_sibling(self):
        companies = [Listed("FOXA", "Fox A", "Communication Services", 8), Listed("FOX", "Fox B", "Communication Services", 8)]

        self.assertEqual(eligible(companies, {"FOX"}), [])

    def test_captive_finance_filers_are_dropped_each_with_a_reason(self):
        companies = [Listed(ticker, ticker, "Consumer Discretionary", 100 + i) for i, ticker in enumerate(CAPTIVE_FINANCE)]

        self.assertEqual(eligible(companies, set()), [])
        self.assertEqual(set(CAPTIVE_FINANCE), {"F", "GM", "PCAR"})
        for ticker, reason in CAPTIVE_FINANCE.items():
            self.assertTrue(reason.strip(), ticker)


class DrawTests(unittest.TestCase):
    def test_one_company_per_sector_then_three_extras(self):
        picks = draw(_companies(), SEED, _always)

        self.assertEqual(len(picks), 12)
        self.assertEqual([p.slot for p in picks[:9]], list(DRAWN_SECTORS))
        for pick in picks[:9]:
            self.assertEqual(pick.listed.sector, pick.slot)
        self.assertEqual([p.slot for p in picks[9:]], ["extra"] * 3)
        self.assertEqual(len({p.listed.ticker for p in picks}), 12)

    def test_the_same_seed_gives_the_same_draw_and_another_seed_a_different_one(self):
        companies = _companies(6)

        first = [p.listed.ticker for p in draw(companies, SEED, _always)]

        self.assertEqual([p.listed.ticker for p in draw(companies, SEED, _always)], first)
        self.assertNotEqual([p.listed.ticker for p in draw(companies, SEED + 1, _always)], first)

    def test_the_draw_follows_the_documented_order(self):
        companies = _companies(4)
        # Sectors alphabetically, each sector's sorted tickers shuffled by one shared seeded generator, then the sorted
        # leftover pool shuffled by the same generator and its first 3 taken.
        rng = random.Random(SEED)
        expected = []
        for sector in sorted(DRAWN_SECTORS):
            tickers = sorted(c.ticker for c in companies if c.sector == sector)
            rng.shuffle(tickers)
            expected.append(tickers[0])
        pool = sorted(c.ticker for c in companies if c.ticker not in expected)
        rng.shuffle(pool)
        expected += pool[:3]

        self.assertEqual([p.listed.ticker for p in draw(companies, SEED, _always)], expected)

    def test_a_company_with_no_10k_gives_way_to_the_next_in_its_sector(self):
        companies = _companies()
        first_pick = draw(companies, SEED, _always)[0]

        picks = draw(companies, SEED, lambda ticker: ticker != first_pick.listed.ticker)

        self.assertNotEqual(picks[0].listed.ticker, first_pick.listed.ticker)
        self.assertEqual(picks[0].slot, first_pick.slot)
        self.assertEqual(picks[0].skipped, (first_pick.listed.ticker,))
        self.assertNotIn(first_pick.listed.ticker, {p.listed.ticker for p in picks})

    def test_a_sector_with_no_10k_at_all_stops_the_draw(self):
        companies = _companies()

        with self.assertRaises(ValueError) as raised:
            draw(companies, SEED, lambda ticker: not ticker.startswith("UTI"))

        self.assertIn("Utilities", str(raised.exception))

    def test_too_few_companies_for_the_extras_stops_the_draw(self):
        with self.assertRaises(ValueError):
            draw(_companies(1), SEED, _always)


if __name__ == "__main__":
    unittest.main()
