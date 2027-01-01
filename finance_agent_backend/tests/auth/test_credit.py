"""Prepaid credit: what is left, when a person is warned, and when nothing new may start (real PostgreSQL, nothing paid)."""

import unittest
from decimal import Decimal

from app.models import AiCall
from app.services.ai_usage import CHAT, CREDIT_USED_UP
from app.services.credit_service import FINE, LOW, NO_CREDIT, USED_UP, CreditError, add_entry, credit_of, credits_of, entries_of
from app.services.gateway_keys import NO_CREDIT as NO_CREDIT_REPLY
from app.services.gateway_keys import GatewayKeyError, open_account, set_key
from tests.auth.test_gateway_keys import KEY, GatewayKeyCase
from tests.test_ai_usage import FakeGateway, answered_by


class CreditCase(GatewayKeyCase):
    def setUp(self):
        super().setUp()
        self.user = self.add("payer")

    def top_up(self, amount, note=None):
        return add_entry(self.db, self.user, Decimal(amount), note)

    def spend(self, amount):
        self.db.add(AiCall(user_id=self.user.id, purpose=CHAT, turn_id="test", model="m", cost_usd=Decimal(amount)))
        self.db.commit()

    def credit(self):
        return credit_of(self.db, self.user)


class CreditStateTests(CreditCase):
    def test_the_state_changes_exactly_at_80_and_at_100_percent(self):
        self.assertEqual(self.credit().state, NO_CREDIT)
        self.top_up("10")
        for cost, left, state in (("7.9999", "2.0001", FINE), ("0.0001", "2", LOW), ("1.9999", "0.0001", LOW),
                                  ("0.0001", "0", USED_UP), ("0.03", "-0.03", USED_UP)):
            self.spend(cost)
            with self.subTest(left=left):
                self.assertEqual((self.credit().left, self.credit().state), (Decimal(left), state))

    def test_the_warning_counts_from_the_latest_top_up(self):
        for _ in range(4):
            self.top_up("25")
            self.spend("23")
        self.top_up("10")  # $18 left of the $110 ever paid, and nothing spent since
        self.assertEqual((self.credit().left, self.credit().state), (Decimal("18"), FINE))
        self.spend("14.39")
        self.assertEqual(self.credit().state, FINE)
        self.spend("0.01")
        self.assertEqual(self.credit().state, LOW)

    def test_what_was_overspent_comes_off_the_next_top_up(self):
        self.top_up("1")
        self.spend("1.04")
        self.top_up("5")
        self.assertEqual((self.credit().left, self.credit().state), (Decimal("4.96"), FINE))

    def test_a_minus_entry_corrects_a_mistake_and_both_stay_listed(self):
        self.top_up("100", " typed one zero too many ")
        self.top_up("-90")
        self.assertEqual(self.credit().left, Decimal(10))
        entries = [(entry.amount_usd, entry.note) for entry in entries_of(self.db, self.user)]
        self.assertEqual(entries, [(Decimal(-90), None), (Decimal(100), "typed one zero too many")])
        self.spend("8")
        self.assertEqual(self.credit().state, LOW)  # 80% of the corrected $10

    def test_each_person_has_their_own_credit(self):
        self.top_up("10")
        self.spend("3")
        both = credits_of(self.db, [self.user.id, self.person.id])
        self.assertEqual((both[self.user.id].left, both[self.person.id].left), (Decimal(7), Decimal(5)))

    def test_a_wrong_entry_is_refused_and_not_kept(self):
        self.top_up("10")
        for user, amount in ((self.user, "0"), (self.user, "1.005"), (self.user, "NaN"), (self.user, "1000.01"),
                             (self.user, "-10.01"), (self.admin, "10")):
            with self.subTest(amount), self.assertRaises(CreditError):
                add_entry(self.db, user, Decimal(amount))
        self.assertEqual(self.credit().left, Decimal(10))


class BlockTests(CreditCase):
    def setUp(self):
        super().setUp()
        set_key(self.db, self.user, KEY)

    def refusal(self):
        with self.assertRaises(GatewayKeyError) as refused:
            open_account(self.db, self.user, CHAT)
        return str(refused.exception)

    def test_a_key_without_credit_starts_nothing_until_credit_is_added(self):
        self.assertEqual(self.refusal(), NO_CREDIT_REPLY)
        self.top_up("1")
        self.assertEqual(open_account(self.db, self.user, CHAT).api_key, KEY)
        self.spend("1")
        self.assertEqual(self.refusal(), CREDIT_USED_UP)
        self.top_up("1")
        self.assertEqual(open_account(self.db, self.user, CHAT).api_key, KEY)

    def test_the_admin_has_no_limit(self):
        self.assertTrue(open_account(self.db, self.admin, CHAT).is_admin)

    def test_a_chat_that_crosses_the_limit_finishes_and_the_next_one_makes_no_call(self):
        self.top_up("1")
        self.spend("0.9999")  # one call costs more than what is left
        client, gateway = self.client(self.user), FakeGateway()
        with answered_by(gateway):
            first = client.post("/chat", json={"message": "What does a moat mean?"})
            made = len(gateway.sent)
            chat = client.post("/chat", json={"message": "And a narrow one?"})
            upload = client.post("/api/documents/upload", files={"file": ("a.htm", b"<html>", "text/html")})
        self.assertIn('"type": "result"', first.text)
        self.assertEqual(self.credit().spent, Decimal("0.9999") + made * Decimal("0.0012291"))
        for blocked in (chat, upload):
            self.assertEqual((blocked.status_code, blocked.json()["detail"]), (403, CREDIT_USED_UP))
        self.assertGreater(made, 0)
        self.assertEqual(len(gateway.sent), made)


class CreditRouteTests(CreditCase):
    def setUp(self):
        super().setUp()
        self.as_admin, self.url = self.client(self.admin), f"/admin/users/{self.user.id}/credit"

    def test_the_admin_adds_credit_and_sees_every_entry(self):
        added = self.as_admin.post(self.url, json={"amount_usd": 10, "note": "paid in cash"})
        self.assertEqual((added.status_code, added.json()["credit"]),
                         (201, {"credit_usd": 10, "left_usd": 10, "state": FINE}))
        self.as_admin.post(self.url, json={"amount_usd": -2.5})
        entries = [(entry["amount_usd"], entry["note"]) for entry in self.as_admin.get(self.url).json()]
        self.assertEqual(entries, [(-2.5, None), (10, "paid in cash")])

    def test_a_refused_amount_gives_the_reason(self):
        refused = self.as_admin.post(self.url, json={"amount_usd": 5000})
        self.assertEqual(refused.status_code, 400)
        self.assertIn("at most $1000", refused.json()["detail"])

    def test_the_list_marks_who_is_low_and_gives_the_admin_no_credit(self):
        self.top_up("10")
        self.spend("8.5")
        listed = {row["id"]: row for row in self.as_admin.get("/admin/users").json()}
        self.assertEqual((listed[self.user.id]["credit"]["state"], listed[self.user.id]["spent_usd"]), (LOW, 8.5))
        self.assertIsNone(listed[self.admin.id]["credit"])

    def test_a_person_reads_only_their_own_credit_and_adds_none(self):
        self.top_up("10")
        other = self.client(self.person)
        self.assertEqual(other.get("/user/credit").json()["left_usd"], 5)
        self.assertEqual(self.client(self.user).get("/user/credit").json()["left_usd"], 10)
        self.assertEqual(other.get(self.url).status_code, 403)
        own = f"/admin/users/{self.person.id}/credit"
        self.assertEqual(other.post(own, json={"amount_usd": 100}).status_code, 403)
        self.assertEqual(credit_of(self.db, self.person).added, 5)
        self.assertIsNone(self.as_admin.get("/user/credit").json())


if __name__ == "__main__":
    unittest.main()
