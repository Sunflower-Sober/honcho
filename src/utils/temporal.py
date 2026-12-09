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

from src.utils.time_bounds import bounded, in_range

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
            try:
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
            except (ValueError, OverflowError):
                # "5000 years ago", "9999 days sober": no date Python (or the database) holds.
                continue
            if date is None or not in_range(date):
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


_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
# Month names as written in a date: capitalised or all capitals, full or a three-letter (Sept)
# abbreviation. Lower case "may" and "march" are ordinary words ("day 30 may be the hardest").
_MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August",
                "September", "October", "November", "December"]
_MONTH_RE = "(" + "|".join(
    alt for full in _MONTH_NAMES
    for alt in dict.fromkeys([full, full.upper(), full[:3], full[:3].upper(), *(["Sept"] if full == "September" else [])])
) + ")"
_DAY = r"(?:[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?"
# Not a measure ("March 10 km") and not "May be"/"May have".
_NOT_MEASURE = r"(?![.,]?\d)(?!\s*(?:km|k|mi|miles?|kg|kgs|lbs?|mg|ml|g|%|percent|minutes?|mins?|hours?|hrs?|days?|weeks?|times?|pounds?|euros?|dollars?)\b)"
_ABS_DATE = re.compile(
    rf"(?<![\w-])(?:(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})"
    rf"|{_MONTH_RE.replace('(', '(?P<m1>', 1)}\.?\s+(?P<d1>{_DAY}){_NOT_MEASURE}(?:,?\s+(?P<y1>\d{{4}}))?"
    rf"|(?P<d2>{_DAY})\s+(?:of\s+)?{_MONTH_RE.replace('(', '(?P<m2>', 1)}\.?(?!\s+(?:be|have|not)\b)(?:,?\s+(?P<y2>\d{{4}}))?)(?![\w-])"
)
def absolute_dates(text: str, ref: dt.datetime | dt.date) -> list[dt.date]:
    """Absolute dates written in ``text`` ("December 31, 2025", "31 Dec", "2025-12-31"), in
    order. The deriver writes absolute dates, which ``resolve`` (relative phrases only) does
    not read. A date without a year is left out: the deriver writes the year (worked out from
    the message time and the tense) on every date that has one, and a date without one is
    recurring (a birthday) or from before that rule. ``ref`` is unused and kept for callers."""
    del ref
    out: list[dt.date] = []
    for m in _ABS_DATE.finditer(text or ""):
        try:
            if m.group("iso"):
                d = dt.date.fromisoformat(m.group("iso"))
            else:
                mon = _MONTHS[(m.group("m1") or m.group("m2"))[:3].lower()]
                day = int(re.sub(r"\D", "", m.group("d1") or m.group("d2")))
                year = m.group("y1") or m.group("y2")
                if not year:
                    continue
                d = dt.date(int(year), mon, day)
            # Year 0001 or 9999 in a fact's text is not a date a span can be built around.
            if in_range(d):
                out.append(d)
        except ValueError:
            continue
    return out


def fact_date(text: str, said: dt.datetime | dt.date) -> dt.date | None:
    """The date a fact is about, when it is not the day it was said: the first absolute date in
    the text that differs from that day, else None."""
    said_d = said.date() if isinstance(said, dt.datetime) else said
    return next((d for d in absolute_dates(text, said_d) if d != said_d), None)


@dataclass(frozen=True)
class Span:
    """When a fact is about, as precisely as it was said: a day, a week, a month, a year, an
    approximate day ("3 weeks ago"), or a duration that runs up to the day said ("3 weeks
    sober": precision "since"). ``start`` and ``end`` are inclusive."""

    start: dt.date
    end: dt.date
    precision: str  # day | week | month | year | approximate | since
    unit: str = "day"  # the unit an approximate span was said in: day, week, month or year
    vague: str = ""  # a vague count ("a few", "a couple of"): the span is that many days before the day said


_ANCHOR_LABEL = re.compile(r"\s*\((?:on |since |week of )?\d{4}(?:-\d{2}){0,2}\)")
_PERIOD = re.compile(r"\b(last|next)\s+(week|month|year)\b", re.I)
_AGO_UNIT = re.compile(r"\b(day|week|month|year)s?\s+ago\b", re.I)
# A vague count is approximate whatever the unit: "a few days ago" names no day.
_VAGUE = re.compile(r"\b(a couple of|couple of|a few|few|several)\b", re.I)


def _span_of(r: Resolved, said: dt.date) -> Span:
    if r.kind == "since":
        return Span(r.date, r.date, "since")
    period = _PERIOD.fullmatch(r.phrase)
    if period:
        unit = period.group(2).lower()
        if unit == "week":
            return Span(r.date, r.date + dt.timedelta(days=6), "week")
        if unit == "month":
            return Span(r.date, r.date.replace(day=_days_in_month(r.date.year, r.date.month)), "month")
        return Span(r.date, dt.date(r.date.year, 12, 31), "year")
    ago = _AGO_UNIT.search(r.phrase)
    vague = _VAGUE.search(r.phrase)
    if ago and vague and ago.group(1).lower() == "day":
        word = vague.group(1).lower()
        word = word if word.startswith("a ") or word == "several" else f"a {word}"
        return Span(r.date, said - dt.timedelta(days=1), "approximate", "day", word)
    if ago and ago.group(1).lower() != "day":
        return Span(r.date, r.date, "approximate", ago.group(1).lower())
    return Span(r.date, r.date, "day")


def time_span(text: str, said: dt.date) -> Span | None:
    """The span a fact is about, worked out again at read time from its text and the day it
    was said (in the user's zone when known), with the resolver ``anchor`` uses at write time,
    so facts stored before spans existed read the same way. The first relative phrase that
    names another day than the day said wins, else the first absolute date with a year."""
    spans = resolve(text, said)
    for r in spans:
        span = _span_of(r, said)
        if span.precision == "since" or (span.start, span.end) != (said, said):
            return span
    # The label anchor() wrote after a phrase at write time ("tonight (2026-03-20)") is that
    # phrase's date in UTC-day terms, not an absolute date the peer gave: leave it out.
    bare, pos = [], 0
    for r in spans:
        bare.append(text[pos:r.end])
        label = _ANCHOR_LABEL.match(text, r.end)
        pos = label.end() if label else r.end
    bare.append(text[pos:])
    d = fact_date("".join(bare), said)
    return Span(d, d, "day") if d else None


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
                return bounded(dt.datetime.strptime(v, fmt).replace(tzinfo=dt.UTC))
            except ValueError:
                return None
    try:
        parsed = dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return None
    # A model-written date outside years 1000-8999 is dropped, not stored (time_bounds.py).
    return bounded(parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.UTC))
