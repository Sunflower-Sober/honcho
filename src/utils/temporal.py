"""Resolve relative dates in a fact against the time of the message that states it.

People write "last Tuesday", "yesterday", "3 weeks sober". A fact stored with those words
goes stale the next day: read a month later, "yesterday" points at the wrong day. The deriver
asks the model for absolute dates; this module is the deterministic backstop that runs on
every fact afterwards, against its own message's time.

``resolve(text, ref)`` finds the relative phrases and their dates. ``anchor(text, ref)``
appends the absolute date after each phrase that is still relative, and returns the date the
fact most plausibly starts (for ``valid_from`` when the model left it empty).

Only plain, unambiguous English forms are handled. Anything else is left alone: a wrong date
is worse than a relative one.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "couple of": 2, "a couple of": 2, "few": 3, "a few": 3,
}
_NUM = r"(\d{1,4}|a couple of|couple of|a few|few|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_UNIT = r"(day|week|month|year)s?"


@dataclass(frozen=True)
class Resolved:
    start: int  # span in the text
    end: int
    phrase: str
    date: dt.date
    # "point": the phrase names when something happened ("yesterday");
    # "since": a duration that started on `date` ("3 weeks sober").
    kind: str


def _num(word: str) -> int:
    word = word.lower().strip()
    if word.isdigit():
        return int(word)
    return NUMBER_WORDS[word]


def _minus(ref: dt.date, n: int, unit: str) -> dt.date:
    unit = unit.lower().rstrip("s")
    if unit == "day":
        return ref - dt.timedelta(days=n)
    if unit == "week":
        return ref - dt.timedelta(weeks=n)
    if unit == "month":
        month = ref.month - n
        year = ref.year + (month - 1) // 12
        month = (month - 1) % 12 + 1
        day = min(ref.day, _days_in_month(year, month))
        return dt.date(year, month, day)
    # year
    try:
        return ref.replace(year=ref.year - n)
    except ValueError:  # 29 Feb
        return ref.replace(year=ref.year - n, day=28)


def _days_in_month(year: int, month: int) -> int:
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    return (nxt - dt.timedelta(days=1)).day


_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # "3 weeks sober", "two months clean", "90 days sober"
    (re.compile(rf"\b{_NUM}\s+{_UNIT}\s+(sober|clean|alcohol[- ]free|drink[- ]free|smoke[- ]free)\b", re.I), "sober"),
    # "sober for 3 weeks", "clean for two months"
    (re.compile(rf"\b(sober|clean)\s+for\s+(?:about\s+|almost\s+|over\s+)?{_NUM}\s+{_UNIT}\b", re.I), "sober_for"),
    # "3 days ago", "a week ago", "a couple of months ago"
    (re.compile(rf"\b{_NUM}\s+{_UNIT}\s+ago\b", re.I), "ago"),
    # "last tuesday", "this friday", "next monday", "on tuesday" is too ambiguous
    (re.compile(r"\b(last|this|next|past)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I), "weekday"),
    (re.compile(r"\b(last|next)\s+(week|month|year)\b", re.I), "period"),
    (re.compile(r"\b(the day before yesterday|day before yesterday)\b", re.I), "dby"),
    (re.compile(r"\b(yesterday|last night)\b", re.I), "yesterday"),
    (re.compile(r"\b(tomorrow)\b", re.I), "tomorrow"),
    (re.compile(r"\b(today|tonight|this morning|this afternoon|this evening)\b", re.I), "today"),
]


def resolve(text: str, ref: dt.datetime | dt.date) -> list[Resolved]:
    """Every relative date phrase in ``text`` with its absolute date, in text order.
    Overlapping matches keep the first, longest pattern (patterns are ordered)."""
    ref_date = ref.date() if isinstance(ref, dt.datetime) else ref
    found: list[Resolved] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    for pattern, kind in _PATTERNS:
        for m in pattern.finditer(text):
            if not free(m.start(), m.end()):
                continue
            date: dt.date | None = None
            out_kind = "point"
            if kind == "sober":
                date = _minus(ref_date, _num(m.group(1)), m.group(2))
                out_kind = "since"
            elif kind == "sober_for":
                date = _minus(ref_date, _num(m.group(2)), m.group(3))
                out_kind = "since"
            elif kind == "ago":
                date = _minus(ref_date, _num(m.group(1)), m.group(2))
            elif kind == "weekday":
                target = WEEKDAYS.index(m.group(2).lower())
                which = m.group(1).lower()
                delta = (ref_date.weekday() - target) % 7
                if which in ("last", "past"):
                    date = ref_date - dt.timedelta(days=delta or 7)
                elif which == "this":
                    # The named day in the current Monday-to-Sunday week.
                    date = ref_date + dt.timedelta(days=target - ref_date.weekday())
                else:  # next
                    ahead = (target - ref_date.weekday()) % 7
                    date = ref_date + dt.timedelta(days=ahead or 7)
            elif kind == "period":
                unit = m.group(2).lower()
                sign = -1 if m.group(1).lower() == "last" else 1
                if unit == "week":
                    monday = ref_date - dt.timedelta(days=ref_date.weekday())
                    date = monday + dt.timedelta(weeks=sign)
                elif unit == "month":
                    date = _minus(ref_date.replace(day=1), -sign, "month")
                else:
                    date = dt.date(ref_date.year + sign, 1, 1)
            elif kind == "dby":
                date = ref_date - dt.timedelta(days=2)
            elif kind == "yesterday":
                date = ref_date - dt.timedelta(days=1)
            elif kind == "tomorrow":
                date = ref_date + dt.timedelta(days=1)
            elif kind == "today":
                date = ref_date
            if date is None:
                continue
            taken.append((m.start(), m.end()))
            found.append(Resolved(m.start(), m.end(), m.group(0), date, out_kind))
    found.sort(key=lambda r: r.start)
    return found


def _label(r: Resolved) -> str:
    if r.kind == "since":
        return f"since {r.date.isoformat()}"
    granular = r.phrase.lower()
    if re.search(r"\b(month)\b", granular) and "ago" not in granular:
        return r.date.strftime("%Y-%m")
    if re.search(r"\byear\b", granular) and "ago" not in granular:
        return str(r.date.year)
    if re.search(r"\bweek\b", granular) and "ago" not in granular:
        return f"week of {r.date.isoformat()}"
    return r.date.isoformat()


def anchor(text: str, ref: dt.datetime | dt.date) -> tuple[str, dt.date | None]:
    """``text`` with each still-relative phrase followed by its absolute date in
    parentheses, and the start date the fact implies (the first resolved phrase), or
    None. A phrase already followed by a date in parentheses is left as it is."""
    spans = resolve(text, ref)
    if not spans:
        return text, None
    out: list[str] = []
    pos = 0
    for r in spans:
        out.append(text[pos:r.end])
        following = text[r.end:r.end + 16]
        if not re.match(r"\s*\((?:on |since )?\d{4}", following):
            out.append(f" ({_label(r)})")
        pos = r.end
    out.append(text[pos:])
    return "".join(out), spans[0].date


_HISTORY_CUE = re.compile(
    r"\b(when did|when was|when were|how long|since when|before|used to|earlier|previous(ly)?|"
    r"originally|first time|last time|at first|back then|changed|anymore|any more|no longer|"
    r"ago|history|what did i (say|tell)|did i (say|tell|mention))\b",
    re.I,
)


def asks_about_past(query: str) -> bool:
    """True when the query asks about earlier states or timing, so facts that were true
    before (and since replaced) are as relevant as current ones."""
    return bool(_HISTORY_CUE.search(query or ""))


def parse_when(value: str | None) -> dt.datetime | None:
    """A model-written date ("2026-03-04", "2026-03", "2026", full ISO) as an aware UTC
    datetime at its start, or None when it is empty or not a date."""
    if not value:
        return None
    v = value.strip()
    for fmt, size in (("%Y-%m-%d", 10), ("%Y-%m", 7), ("%Y", 4)):
        if len(v) == size:
            try:
                return dt.datetime.strptime(v, fmt).replace(tzinfo=dt.UTC)
            except ValueError:
                return None
    try:
        parsed = dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.UTC)
