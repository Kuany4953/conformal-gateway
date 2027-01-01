"""Inline PII redaction on the path to the model, restored on the way back.

Utterances reaching this gateway go straight to a third-party model. Anything
personal in them leaves the caller's control at that moment, so identifiers
are replaced with stable placeholders before the call and substituted back
into the returned tool arguments afterwards. The caller sees their own values;
the provider never does.

Placeholders are stable within a request: the same email mentioned twice
becomes ``[EMAIL_1]`` both times. That matters here specifically, because the
consensus score compares tool calls across an ensemble of prompt framings. If
redaction were non-deterministic, identical routing decisions would look like
disagreement and the confidence signal would collapse.

What this is not
----------------
Pattern matching catches structured identifiers -- emails, phone numbers,
payment cards, national insurance and social security numbers, IP addresses.
It does not catch names, nor an address written in prose, nor anything whose
form it has not been taught. Treat it as defence in depth, never as a
compliance control or an anonymisation guarantee.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class PiiKind(StrEnum):
    """Categories of structured identifier this module recognises."""

    EMAIL = "EMAIL"
    PHONE = "PHONE"
    CARD = "CARD"
    SSN = "SSN"
    IP = "IP"


#: Ordered: earlier patterns win, so a card number is not first eaten by the
#: looser phone pattern.
# Every numeric pattern is fenced by digit look-around. Without it the phone
# pattern happily matches a ten-digit window inside a longer order number,
# rewriting "1234567890123" as "123[PHONE_1]" -- corrupting an argument that
# was never personal data to begin with.
_PATTERNS: tuple[tuple[PiiKind, re.Pattern[str]], ...] = (
    (PiiKind.EMAIL, re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")),
    (PiiKind.CARD, re.compile(r"(?<!\d)(?:\d[ -]*?){13,19}(?!\d)")),
    (PiiKind.SSN, re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    (PiiKind.IP, re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")),
    (
        PiiKind.PHONE,
        re.compile(
            r"(?<!\d)(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\d)"
        ),
    ),
)


def luhn_valid(digits: str) -> bool:
    """Whether a digit string passes the Luhn checksum.

    Used to keep order numbers and long identifiers from being mistaken for
    payment cards. A false positive here is not harmless: it would corrupt a
    legitimate argument on its way to the model.
    """
    stripped = [int(c) for c in digits if c.isdigit()]
    if len(stripped) < 13:
        return False
    total = 0
    for i, digit in enumerate(reversed(stripped)):
        if i % 2 == 1:
            doubled = digit * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += digit
    return total % 10 == 0


@dataclass(slots=True)
class RedactionReport:
    """What was removed, without repeating any of it.

    Counts are safe to log and to return to the caller. The mapping is not,
    and is held only for the lifetime of the request.
    """

    counts: dict[str, int] = field(default_factory=dict)
    _mapping: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def total(self) -> int:
        """How many identifiers were replaced."""
        return sum(self.counts.values())

    @property
    def kinds(self) -> list[str]:
        """Which categories were seen, sorted."""
        return sorted(self.counts)

    def restore(self, text: str) -> str:
        """Substitute original values back into ``text``."""
        for placeholder, original in self._mapping.items():
            text = text.replace(placeholder, original)
        return text

    def restore_args(self, args: dict[str, Any]) -> dict[str, Any]:
        """Restore originals throughout a tool-argument mapping."""
        return {k: self.restore(v) if isinstance(v, str) else v for k, v in args.items()}


def redact(text: str) -> tuple[str, RedactionReport]:
    """Replace structured identifiers in ``text`` with stable placeholders.

    Returns:
        The redacted text and a report able to reverse the substitution.
    """
    report = RedactionReport()
    seen: dict[str, str] = {}

    for kind, pattern in _PATTERNS:

        def _replace(match: re.Match[str], kind: PiiKind = kind) -> str:
            value = match.group(0)
            if kind is PiiKind.CARD and not luhn_valid(value):
                return value  # not a card; leave it for a later pattern
            if value in seen:
                return seen[value]
            index = report.counts.get(kind.value, 0) + 1
            report.counts[kind.value] = index
            placeholder = f"[{kind.value}_{index}]"
            seen[value] = placeholder
            report._mapping[placeholder] = value
            return placeholder

        text = pattern.sub(_replace, text)

    return text, report
