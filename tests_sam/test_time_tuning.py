"""Read-time knobs (TimeTuning): labels, passed plans, event days, history cue."""

import datetime as dt

import pytest

from src.crud.hybrid_context import OFF, Item, TimeTuning, render, select_items

REF = dt.datetime(2026, 3, 20, 12, tzinfo=dt.UTC)


def day(y, m, d):
    return dt.datetime(y, m, d, 9, tzinfo=dt.UTC)


def fact(i, text, said, valid_from=None, valid_to=None, score=1.0):
    return Item("fact", i, text, said, score, valid_to, None, valid_from=valid_from)


# The time comes from the fact's text (as the deriver writes it), never from valid_from.
PLAN = fact("p", "Court hearing at Dunmore Hall on 2 March 2026", day(2026, 2, 20), valid_from=day(2026, 3, 2))
AHEAD = fact("a", "Holiday in Varra on 1 April 2026", day(2026, 3, 1), valid_from=day(2026, 4, 1))
EVENT = fact("e", "Started at Brenvale Yard on 10 January 2026", day(2026, 3, 1), valid_from=day(2026, 1, 10))
PLAIN = fact("s", "Lives with Sasha", day(2026, 3, 1))


def test_all_off_renders_as_sam_temporal_did():
    text = render([PLAN, EVENT, PLAIN], REF, "u", OFF)
    assert text.splitlines()[0] == "Current facts (date said):"
    assert "outcome unknown" not in text and "days ago)" not in text


def test_passed_plan_gets_its_own_section_and_a_future_one_its_countdown():
    tt = TimeTuning(plan_clock=True)
    lines = render([PLAN, AHEAD, PLAIN], REF, "u", tt).splitlines()
    i = lines.index("Plans whose date has passed, outcome unknown (date said):")
    assert "Court hearing" in lines[i + 1] and "planned for 2026-03-02" in lines[i + 1]
    assert any("Holiday in Varra on 1 April 2026 (planned for 2026-04-01, in 12 days)" in x for x in lines[:i])


def test_event_days_gives_the_number_and_latest_label_the_honest_heading():
    tt = TimeTuning(event_days=True, latest_label=True)
    lines = render([EVENT, PLAIN], REF, "u", tt).splitlines()
    assert lines[0].startswith("Latest known facts")
    assert any("Started at Brenvale Yard on 10 January 2026 (on 2026-01-10, 69 days ago)" in x for x in lines)


def test_a_capped_budget_keeps_the_same_set_and_the_text_fits():
    from src.crud.hybrid_context import approx_tokens, render_within
    facts = [fact(f"f{i}", f"u went to the clinic in Varra on 2026-01-{i % 28 + 1:02d}", day(2026, 3, 1),
                  score=1.0 - i / 100) for i in range(40)]
    tuned = select_items(facts, [], 400, REF, "u", TimeTuning())
    bare = select_items(facts, [], 400, REF, "u", OFF)
    assert 0 < len(tuned) < 40 and [i.id for i in tuned] == [i.id for i in bare]
    text = render_within(tuned, REF, "u", TimeTuning(), 400)
    assert approx_tokens(text) <= 400
    assert sum(f"{i.text}" in text for i in tuned) == len(tuned)  # every kept fact is shown
    # Some room left: the top-ranked lines keep their notes, the lowest lose theirs.
    few = facts[:10]
    room = approx_tokens(render(few, REF, "u", OFF)) + 40
    assert len(select_items(few, [], room, REF, "u")) == 10
    some = render_within(few, REF, "u", TimeTuning(), room)
    notes = [ln for ln in some.splitlines() if "days ago)" in ln]
    assert approx_tokens(some) <= room and 0 < len(notes) < 10
    assert "2026-01-01, 78 days ago)" in some  # f0, the top-ranked line
    roomy = render_within(tuned, REF, "u", TimeTuning(), 10_000)
    assert roomy == render(tuned, REF, "u", TimeTuning())


def test_an_unknown_knob_fails_by_name_and_strings_parse():
    from src.exceptions import ValidationException
    with pytest.raises(ValidationException) as e:
        TimeTuning.parse({"plan_clok": True})
    assert e.value.status_code == 400 and "plan_clok" in e.value.detail
    assert TimeTuning.parse(None) == TimeTuning()
    assert TimeTuning.parse({"plan_clock": "false", "event_days": "0", "latest_label": "maybe"}) == TimeTuning(
        plan_clock=False, event_days=False)
    assert TimeTuning.parse({"no_history_cue": "true"}).no_history_cue is True


def test_a_plan_for_today_has_not_passed():
    ref = dt.datetime(2026, 3, 20, 12, tzinfo=dt.timezone(dt.timedelta(hours=-4)))
    today = fact("t", "Court hearing at Dunmore Hall on 20 March 2026", day(2026, 3, 10))
    assert "outcome unknown" not in render([today], ref, "u")


NY = dt.timezone(dt.timedelta(hours=-4))


def test_days_are_the_users_days():
    from src.utils.temporal import anchor
    said = dt.datetime(2026, 3, 19, 20, 30, tzinfo=NY).astimezone(dt.UTC)  # 00:30 UTC on the 20th
    # What the write-time step really stores: the text anchored to the UTC day, and its date.
    text, start = anchor("u has a court hearing at Dunmore Hall tomorrow", said)
    assert text.endswith("tomorrow (2026-03-21)") and start == dt.date(2026, 3, 21)
    tomorrow = fact("t", text, said, valid_from=dt.datetime(2026, 3, 21, tzinfo=dt.UTC))
    out = render([tomorrow], dt.datetime(2026, 3, 19, 21, tzinfo=NY), "u")
    assert "- [2026-03-19, today]" in out and "(planned for 2026-03-20, in 1 day)" in out
    tonight_text, _ = anchor("u is going to a meeting tonight", said)  # "(2026-03-20)", UTC day
    out = render([fact("n", tonight_text, said)], dt.datetime(2026, 3, 19, 21, tzinfo=NY), "u")
    assert "planned" not in out  # tonight is the user's today, not a plan for the next day
    yest_text, _ = anchor("u relapsed yesterday", said)
    out = render([fact("y", yest_text, said)], dt.datetime(2026, 3, 19, 21, tzinfo=NY), "u")
    assert "(on 2026-03-18, 1 day ago)" in out
    # Without the user's zone, a plan dated the UTC day before may still be today for them.
    late = fact("l", "Court hearing at Dunmore Hall on 20 March 2026", day(2026, 3, 10))
    assert "outcome unknown" not in render([late], dt.datetime(2026, 3, 21, 1, tzinfo=dt.UTC), "u")
    assert "outcome unknown" in render([late], dt.datetime(2026, 3, 22, 1, tzinfo=dt.UTC), "u")


def _note(text: str, said: dt.datetime, ref: dt.datetime) -> str:
    """The rendered line for one fact, as it would be anchored at write time."""
    from src.utils.temporal import anchor
    return render([fact("x", anchor(text, said.astimezone(dt.UTC))[0], said)], ref, "u").splitlines()[1]


# Said Tuesday 10 Nov 2026 (user's zone known), at the start, the middle and after the end.
SAID = dt.datetime(2026, 11, 10, 15, tzinfo=NY)


@pytest.mark.parametrize(("ref", "note"), [
    (dt.datetime(2026, 11, 20, 12, tzinfo=NY), "(planned for December 2026)"),
    (dt.datetime(2026, 12, 1, 12, tzinfo=NY), "(planned for December 2026)"),   # start
    (dt.datetime(2026, 12, 15, 12, tzinfo=NY), "(planned for December 2026)"),  # middle
    (dt.datetime(2026, 12, 31, 12, tzinfo=NY), "(planned for December 2026)"),  # last day
    (dt.datetime(2027, 1, 1, 12, tzinfo=NY), "(planned for December 2026; outcome unknown)"),  # after
])
def test_a_month_plan_passes_only_after_the_month(ref: dt.datetime, note: str):
    line = _note("u plans to move to Leeds next month", SAID, ref)
    assert line.endswith(note) and "days" not in line.split("] ", 1)[1]


@pytest.mark.parametrize(("ref", "note"), [
    (dt.datetime(2026, 11, 16, 12, tzinfo=NY), "(planned for the week of 2026-11-16)"),  # start
    (dt.datetime(2026, 11, 19, 12, tzinfo=NY), "(planned for the week of 2026-11-16)"),  # middle
    (dt.datetime(2026, 11, 23, 12, tzinfo=NY), "(planned for the week of 2026-11-16; outcome unknown)"),
])
def test_a_week_plan_passes_only_after_the_week(ref: dt.datetime, note: str):
    assert _note("u starts the new job next week", SAID, ref).endswith(note)


@pytest.mark.parametrize(("ref", "note"), [
    (dt.datetime(2026, 12, 20, 12, tzinfo=NY), "(planned for 2027)"),
    (dt.datetime(2027, 6, 1, 12, tzinfo=NY), "(planned for 2027)"),  # middle
    (dt.datetime(2028, 1, 2, 12, tzinfo=NY), "(planned for 2027; outcome unknown)"),
])
def test_a_year_plan_across_the_year_end(ref: dt.datetime, note: str):
    assert _note("u wants to run a marathon next year", SAID, ref).endswith(note)


def test_periods_in_the_past_keep_their_precision():
    ref = dt.datetime(2026, 12, 4, 12, tzinfo=NY)
    assert _note("u moved to Leeds last month", SAID, ref).endswith("(in October 2026)")
    assert _note("u relapsed last week", SAID, ref).endswith("(in the week of 2026-11-02)")
    assert _note("u quit the job last year", SAID, ref).endswith("(in 2025)")
    assert _note("u relapsed three weeks ago", SAID, ref).endswith("(around the week of 2026-10-19)")
    assert _note("u relapsed two months ago", SAID, ref).endswith("(around September 2026)")
    assert _note("u quit drinking three years ago", SAID, ref).endswith("(around 2023)")


@pytest.mark.parametrize("phrase", ["a few days ago", "a couple of days ago", "few days ago"])
def test_a_vague_count_of_days_names_no_day(phrase: str):
    line = _note(f"u relapsed {phrase}", SAID, dt.datetime(2026, 12, 4, 12, tzinfo=NY))
    word = "a couple of" if "couple" in phrase else "a few"
    assert "days ago)" not in line and line.endswith(f"({word} days before 10 Nov 2026)")


def test_an_exact_count_of_days_keeps_its_day():
    line = _note("u relapsed 3 days ago", SAID, dt.datetime(2026, 12, 4, 12, tzinfo=NY))
    assert line.endswith("(on 2026-11-07, 27 days ago)")


SYD = dt.timezone(dt.timedelta(hours=10))


@pytest.mark.parametrize(("text", "note"), [
    ("u is going to a meeting today", None),
    ("u is going to a meeting tonight", None),
    ("u has a court hearing tomorrow", "(planned for 2026-03-21, in 1 day)"),
    ("u relapsed yesterday", "(on 2026-03-19, 1 day ago)"),
])
def test_the_users_day_at_a_positive_offset(text: str, note: str | None):
    """08:00 on 20 March at UTC+10 is still 19 March in UTC: the anchor label is a day early."""
    said = dt.datetime(2026, 3, 20, 8, tzinfo=SYD)
    line = _note(text, said, dt.datetime(2026, 3, 20, 9, tzinfo=SYD))
    assert line.startswith("- [2026-03-20, today]")
    if note is None:
        assert "planned" not in line and "ago)" not in line
    else:
        assert line.endswith(note)


@pytest.mark.parametrize("ref", [dt.datetime(2026, 11, 12, tzinfo=NY), dt.datetime(2027, 2, 1, tzinfo=NY)])
def test_a_since_fact_shows_its_date_said_and_no_invented_day(ref: dt.datetime):
    line = _note("u is 3 weeks sober", SAID, ref)
    assert line.startswith("- [2026-11-10, ") and line.endswith("(as of 2026-11-10)")
    assert "planned" not in line and "days ago)" not in line


def test_a_since_line_keeps_its_date_said_when_the_budget_drops_notes():
    from src.crud.hybrid_context import approx_tokens, render_within
    from src.utils.temporal import anchor
    ref = dt.datetime(2026, 12, 4, 12, tzinfo=NY)
    items = [fact(f"f{i}", anchor("u is 3 weeks sober", SAID)[0], SAID, score=1 - i / 10) for i in range(3)]
    budget = approx_tokens(render(items, ref, "u", OFF))
    out = render_within(items, ref, "u", TimeTuning(), budget)
    assert "as of" not in out and approx_tokens(out) <= budget
    assert all(ln.startswith("- [2026-11-10, ") for ln in out.splitlines()[1:])


def test_a_day_plan_across_the_year_end():
    said = dt.datetime(2026, 12, 28, 15, tzinfo=NY)
    assert _note("u sees their sister on 4 January 2027", said, dt.datetime(2026, 12, 30, tzinfo=NY)).endswith(
        "(planned for 2027-01-04, in 5 days)")
    assert _note("u sees their sister on 4 January 2027", said, dt.datetime(2027, 1, 6, tzinfo=NY)).endswith(
        "(planned for 2027-01-04, 2 days ago; outcome unknown)")


def test_the_budget_falls_back_to_off_when_only_the_heading_is_over():
    from src.crud.hybrid_context import approx_tokens, render_within
    items = [PLAIN]  # no note at all: only the "Latest known facts" heading is longer than OFF's
    budget = approx_tokens(render(items, REF, "u", OFF))
    assert approx_tokens(render(items, REF, "u", TimeTuning())) > budget
    assert render_within(items, REF, "u", TimeTuning(), budget) == render(items, REF, "u", OFF)


NO_YEAR_SAID = day(2026, 12, 1)


@pytest.mark.parametrize("text", [
    "u relapsed on March 3 due to stress", "u missed an appointment on March 3",
    "u lives next to the park since March 3", "u will never drink again after March 3",
    "u wants to forget the relapse on March 3", "u has been sober since March 3 and will keep going",
    "u's daughter's birthday is March 3",
])
def test_a_date_without_a_year_gets_no_note(text: str):
    out = render([fact("x", text, NO_YEAR_SAID)], dt.datetime(2026, 12, 4, tzinfo=dt.UTC), "u")
    assert "planned" not in out and "2027" not in out and "days ago)" not in out


def test_only_a_date_with_its_year_is_read():
    from src.utils.temporal import absolute_dates
    assert absolute_dates("u has a job interview on December 5", NO_YEAR_SAID) == []
    assert absolute_dates("u relapsed on 3 March 2026", NO_YEAR_SAID) == [dt.date(2026, 3, 3)]
    assert absolute_dates("u has a job interview on December 5, 2026", NO_YEAR_SAID) == [dt.date(2026, 12, 5)]
    out = render([fact("j", "u has a job interview on December 5, 2026", NO_YEAR_SAID)],
                 dt.datetime(2026, 12, 4, tzinfo=dt.UTC), "u")
    assert "planned for 2026-12-05, in 1 day)" in out


@pytest.mark.parametrize("phrase", ["u says day 30 may be the hardest", "u ran march 10 km",
                                    "u runs March 10 km each week", "u thinks Day 30 May be hard"])
def test_ordinary_words_are_not_dates(phrase: str):
    from src.utils.temporal import absolute_dates
    assert absolute_dates(phrase, day(2026, 3, 1)) == []


def test_the_default_is_the_measured_arm():
    # all three on by default
    assert TimeTuning() == TimeTuning(latest_label=True, plan_clock=True, event_days=True, no_history_cue=False)
    text = render([PLAN, EVENT, PLAIN], REF, "u")
    assert text.splitlines()[0].startswith("Latest known facts")
    assert "outcome unknown" in text and "days ago)" in text


def test_absolute_dates_in_the_text_count_when_valid_from_is_the_day_said():
    from src.utils.temporal import absolute_dates, fact_date
    said = day(2025, 12, 22)
    text = "On December 22, 2025, u booked a pottery taster at Brindlewick Studio for December 31, 2025."
    assert absolute_dates(text, said) == [dt.date(2025, 12, 22), dt.date(2025, 12, 31)]
    assert fact_date(text, said) == dt.date(2025, 12, 31)
    assert fact_date("u started at Brenvale on 10 Jan", day(2026, 3, 1)) is None  # no year, no date
    assert fact_date("u started at Brenvale on 10 Jan 2026", day(2026, 3, 1)) == dt.date(2026, 1, 10)
    assert fact_date("u met Ysolde on 2026-02-30", said) is None  # not a date
    plan = fact("q", text, said)  # valid_from left at the day said, as the fork stores it
    lines = render([plan], dt.datetime(2026, 1, 19, tzinfo=dt.UTC), "u", TimeTuning(plan_clock=True)).splitlines()
    assert lines[0].startswith("Plans whose date has passed") and "planned for 2025-12-31, 19 days ago" in lines[1]


@pytest.mark.parametrize("extra", range(0, 60, 3))
def test_a_closed_fact_never_renders_as_current_at_the_budget_edge(extra: int):
    """Whatever the budget (notes kept, notes dropped, or the OFF fallback), a closed fact sits
    under the Earlier heading or is not shown; never under the current one."""
    from src.crud.hybrid_context import approx_tokens, render_within
    old = Item("fact", "old", "u works at the bakery", day(2026, 1, 5), 0.95, day(2026, 3, 4), "new")
    new = fact("new", "u works at the library", day(2026, 3, 4), score=0.0)
    facts = [old, new] + [fact(f"f{i}", f"u went to the clinic in Varra on 2026-02-{i % 28 + 1:02d}",
                               day(2026, 3, 1), score=0.9 - i / 100) for i in range(30)]
    budget = approx_tokens(render(select_items(facts, [], 300, REF, "u"), REF, "u", OFF)) + extra
    chosen = select_items(facts, [], budget, REF, "u")
    out = render_within(chosen, REF, "u", TimeTuning(), budget)
    assert approx_tokens(out) <= budget
    current, earlier = out.split("Earlier facts")[0], out.split("Earlier facts")[-1]
    assert "bakery" not in current
    if any(i.id == "old" for i in chosen):
        assert "Earlier facts" in out and "bakery" in earlier


@pytest.mark.parametrize("budget", [120, 300, 500, 700, 892])
@pytest.mark.parametrize("n", [5, 20, 60])
def test_the_answer_fits_the_budget_by_the_backends_count(budget: int, n: int):
    """The Sunflower backend counts len(text) // 4 on the stripped answer and asks again when it
    is over max_tokens: every line's "- " and newline are inside the budget, notes included."""
    from src.crud.hybrid_context import approx_tokens, render_within
    facts = [fact(f"f{i}", f"u went to the clinic in Varra on 2026-0{i % 2 + 1}-{i % 28 + 1:02d} with Mira",
                  day(2026, 3, 1), score=1.0 - i / 100) for i in range(n)]
    facts += [fact(f"p{i}", f"u plans to move to Leeds next month and {i}", day(2026, 2, 1), score=0.5)
              for i in range(n // 5)]
    chosen = select_items(facts, [], budget, REF, "u")
    out = render_within(chosen, REF, "u", TimeTuning(), budget).strip()
    assert len(out) // 4 <= budget and approx_tokens(out) <= budget
