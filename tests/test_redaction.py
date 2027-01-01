"""Tests for inline PII redaction."""

from __future__ import annotations

import pytest

from gateway.redaction import PiiKind, luhn_valid, redact


class TestLuhn:
    @pytest.mark.parametrize("number", ["4532015112830366", "4539578763621486"])
    def test_accepts_valid_cards(self, number: str) -> None:
        assert luhn_valid(number)

    @pytest.mark.parametrize("number", ["4532015112830367", "1234567890123"])
    def test_rejects_invalid(self, number: str) -> None:
        assert not luhn_valid(number)

    def test_rejects_too_short(self) -> None:
        assert not luhn_valid("4532")

    def test_ignores_separators(self) -> None:
        assert luhn_valid("4532 0151 1283 0366")


class TestRedact:
    def test_email(self) -> None:
        text, report = redact("write to kuany@trincoll.edu please")
        assert text == "write to [EMAIL_1] please"
        assert report.counts == {PiiKind.EMAIL.value: 1}

    def test_phone_variants(self) -> None:
        text, report = redact("call (860) 797-2088 or +1 860-797-2088")
        assert "[PHONE_1]" in text and "[PHONE_2]" in text
        assert report.counts[PiiKind.PHONE.value] == 2

    def test_card_with_luhn(self) -> None:
        text, _ = redact("card 4532015112830366 on file")
        assert text == "card [CARD_1] on file"

    def test_ssn_and_ip(self) -> None:
        text, report = redact("ssn 123-45-6789 host 192.168.1.1")
        assert text == "ssn [SSN_1] host [IP_1]"
        assert set(report.kinds) == {PiiKind.SSN.value, PiiKind.IP.value}

    def test_long_order_number_is_left_alone(self) -> None:
        # Regression: the phone pattern once matched a ten-digit window inside
        # a longer digit run, rewriting this as "123[PHONE_1]".
        original = "order number 1234567890123 needs shipping"
        text, report = redact(original)
        assert text == original
        assert report.total == 0

    def test_repeated_value_gets_one_placeholder(self) -> None:
        # Stability matters: the ensemble compares tool calls across framings,
        # so the same entity must redact identically every time.
        text, report = redact("mail a@b.co then a@b.co again")
        assert text.count("[EMAIL_1]") == 2
        assert report.counts[PiiKind.EMAIL.value] == 1

    def test_clean_text_is_untouched(self) -> None:
        text, report = redact("add kente cloth to my basket")
        assert text == "add kente cloth to my basket"
        assert report.total == 0
        assert report.kinds == []


class TestRestore:
    @pytest.mark.parametrize(
        "original",
        [
            "email kuany@trincoll.edu about 4532015112830366",
            "call (860) 797-2088 now",
            "ssn 123-45-6789 host 192.168.1.1 mail a@b.co",
            "nothing sensitive here",
        ],
    )
    def test_round_trips_exactly(self, original: str) -> None:
        text, report = redact(original)
        assert report.restore(text) == original

    def test_restores_inside_tool_arguments(self) -> None:
        _, report = redact("ship to kuany@trincoll.edu")
        restored = report.restore_args({"query": "[EMAIL_1]", "limit": 10})
        assert restored == {"query": "kuany@trincoll.edu", "limit": 10}

    def test_leaves_non_string_arguments_alone(self) -> None:
        _, report = redact("no pii")
        assert report.restore_args({"n": 3, "flag": True}) == {"n": 3, "flag": True}

    def test_report_does_not_leak_values_in_repr(self) -> None:
        _, report = redact("email kuany@trincoll.edu")
        assert "trincoll" not in repr(report)
