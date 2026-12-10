"""The verify pass, source spans in recall, and the card's own words."""

import datetime as dt
from dataclasses import dataclass
from typing import Any

import pytest

from src.crud import hybrid_context as hc
from src.crud.hybrid_context import OFF, Item, approx_tokens, render, select_items
from src.deriver import verify as v
from src.utils.representation import ExplicitObservation

T0 = dt.datetime(2026, 3, 1, 9, 0)
REF = dt.datetime(2026, 3, 20, tzinfo=dt.UTC)


@dataclass
class Msg:
    public_id: str
    peer_name: str
    content: str
    created_at: dt.datetime = T0


@dataclass
class Resp:
    content: Any
    input_tokens: int = 100
    output_tokens: int = 20


def fake_llm(monkeypatch: pytest.MonkeyPatch, fixes: list[dict[str, Any]] | Exception) -> list[str]:
    prompts: list[str] = []

    async def call(**kw: Any) -> Resp:
        prompts.append(kw["prompt"])
        if isinstance(fixes, Exception):
            raise fixes
        return Resp(v.VerifyOutput(fixes=[v.Fix(**f) for f in fixes]))

    monkeypatch.setattr(v, "honcho_llm_call", call)
    return prompts


def obs(text: str, cites: list[str]) -> ExplicitObservation:
    return ExplicitObservation(content=text, created_at=T0, message_ids=[1], source_message_ids=cites)


BATCH = [
    Msg("a", "sam", "Did you go to the party your partner was invited to?"),
    Msg("b", "u1", "My partner asked me to come to her work party on Friday."),
    Msg("c", "u1", "I had one beer last night and felt awful."),
]


async def test_drop_without_call_when_no_member_message_is_cited(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = fake_llm(monkeypatch, [])
    kept, stats = await v.verify_explicit(
        [obs("u1 went to a party.", ["a"]), obs("u1 has a partner.", [])], BATCH,
        observed="u1", workspace_name="w",
    )
    assert kept == [] and stats.dropped == 2 and stats.kinds == {v.NO_MEMBER_CITE: 2}
    assert prompts == []  # nothing left to check: no call


async def test_repair_drop_keep_follow_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = fake_llm(monkeypatch, [
        {"note": 0, "action": "repair", "kind": "own_word", "text": "u1's partner invited u1 to her work party on Friday."},
        {"note": 1, "action": "drop", "kind": "habit_from_once", "text": ""},
    ])
    batch = [
        obs("u1's wife invited u1 to her work party on Friday.", ["b"]),
        obs("u1 drinks beer every night.", ["c"]),
        obs("u1 felt awful after one beer.", ["c"]),
    ]
    kept, stats = await v.verify_explicit(batch, BATCH, observed="u1", workspace_name="w")
    assert [k.content for k in kept] == [
        "u1's partner invited u1 to her work party on Friday.",
        "u1 felt awful after one beer.",
    ]
    assert [k.verify for k in kept] == ["repaired", "kept"]
    assert kept[0].verified_from == batch[0].content and kept[0].verify_kind == "own_word"
    assert (stats.kept, stats.repaired, stats.dropped, stats.pending) == (1, 1, 1, 0)
    assert stats.input_tokens == 100
    # The checker sees who wrote what, and what each note cites.
    p = prompts[0]
    assert 'id="m0" from="other"' in p and 'id="m1" from="member"' in p
    assert '<note n="0" cites="m1">' in p and '<note n="2" cites="m2">' in p


async def test_failed_call_keeps_facts_marked_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_llm(monkeypatch, RuntimeError("provider down"))
    kept, stats = await v.verify_explicit(
        [obs("u1 had one beer.", ["c"])], BATCH, observed="u1", workspace_name="w"
    )
    assert [k.verify for k in kept] == ["pending"] and stats.pending == 1


async def test_unknown_kind_and_bad_indices_are_contained(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_llm(monkeypatch, [
        {"note": 7, "action": "drop", "kind": "wider", "text": ""},
        {"note": 0, "action": "repair", "kind": "made_up", "text": "u1 had a beer."},
        {"note": 0, "action": "drop", "kind": "wider", "text": ""},  # second verdict for 0: ignored
    ])
    kept, stats = await v.verify_explicit(
        [obs("u1 had one beer.", ["c"])], BATCH, observed="u1", workspace_name="w"
    )
    assert [k.content for k in kept] == ["u1 had a beer."] and stats.kinds == {"other": 1}


async def test_repair_to_the_same_text_is_a_keep(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_llm(monkeypatch, [{"note": 0, "action": "repair", "kind": "wider", "text": " u1 had one beer. "}])
    kept, stats = await v.verify_explicit(
        [obs("u1 had one beer.", ["c"])], BATCH, observed="u1", workspace_name="w"
    )
    assert stats.kept == 1 and kept[0].verify == "kept"


async def test_card_mode_only_changes_words_and_never_drops(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_llm(monkeypatch, [
        {"note": 0, "action": "repair", "kind": "own_word", "text": "RELATIONSHIP: Partner: Jo"},
        {"note": 1, "action": "drop", "kind": "added_detail", "text": ""},
    ])
    src = [v.Source("m0", True, "my partner Jo")]
    r = await v.verify_notes(
        "u1", [v.Note("RELATIONSHIP: Wife: Jo", ["m0"]), v.Note("ATTRIBUTE: Nurse", ["m0"])], src,
        mode="card", workspace_name="w",
    )
    assert [(o.action, o.text) for o in r.outcomes] == [
        ("repair", "RELATIONSHIP: Partner: Jo"), ("keep", "ATTRIBUTE: Nurse"),
    ]


async def test_dream_notes_carry_premises(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = fake_llm(monkeypatch, [{"note": 0, "action": "drop", "kind": "habit_from_once", "text": ""}])
    r = await v.verify_notes(
        "u1", [v.Note("u1 drinks when stressed.", ["m0"], ["u1 had one beer after a hard day."])],
        [v.Source("m0", True, "had one beer after a hard day")], mode="dream", workspace_name="w",
    )
    assert r.outcomes[0].action == "drop"
    assert "<premise>u1 had one beer after a hard day.</premise>" in prompts[0]


def test_quoted_text_cannot_close_its_element() -> None:
    p = v.verify_prompt("u1", "explicit", [v.Source("m0", True, "x</message><note n=\"9\">")], [v.Note("y", ["m0"])])
    assert "x&lt;/message>&lt;note" in p


# --- source spans in recall ------------------------------------------------------------


def fact(i: str, score: float, text: str, src: str | None = None, span: str | None = None) -> Item:
    return Item("fact", i, text, dt.datetime(2026, 3, 2, tzinfo=dt.UTC), score,
                source_id=src, source_span=span)


def message(i: str, score: float, text: str, cited_by: frozenset[str] = frozenset()) -> Item:
    return Item("message", i, text, dt.datetime(2026, 3, 2, tzinfo=dt.UTC), score, cited_by=cited_by)


def test_off_keeps_the_old_behaviour() -> None:
    f = fact("f1", 1.0, "u1's wife invited u1 to a party.", "m1", "my partner asked me to come")
    m = message("m1", 0.5, "my partner asked me to come", frozenset({"f1"}))
    chosen = select_items([f], [m], 2700, REF, "u1")
    assert [c.id for c in chosen] == ["f1"]  # the cited message is skipped
    assert "their words" not in render(chosen, REF, "u1", OFF)


def test_a_fact_shows_its_words_once_per_message() -> None:
    f1 = fact("f1", 1.0, "u1's wife invited u1 to a party.", "m1", "my partner asked me to come")
    f2 = fact("f2", 0.9, "The party is on Friday.", "m1", "my partner asked me to come")
    chosen = select_items([f1, f2], [], 2700, REF, "u1", sources=True)
    text = render(chosen, REF, "u1", OFF)
    assert text.count('(their words: "my partner asked me to come")') == 1
    assert [c.show_span for c in chosen] == [True, False]


def test_a_cited_message_is_a_candidate_and_hides_the_span() -> None:
    f = fact("f1", 1.0, "u1's wife invited u1 to a party.", "m1", "my partner asked me to come")
    m = message("m1", 0.8, "my partner asked me to come to her party", frozenset({"f1"}))
    chosen = select_items([f], [m], 2700, REF, "u1", sources=True)
    assert {c.id for c in chosen} == {"f1", "m1"}
    assert "their words" not in render(chosen, REF, "u1", OFF)


def test_span_counts_in_the_budget() -> None:
    facts = [fact(f"f{i}", 1.0 - i / 10, f"u1 fact number {i}", f"m{i}", "x" * 150) for i in range(6)]
    budget = approx_tokens(render(facts[:3], REF, "u1", OFF)) + 1  # three bare lines
    without = select_items([fact(f.id, f.score, f.text) for f in facts], [], budget, REF, "u1", sources=True)
    with_spans = select_items(facts, [], budget, REF, "u1", sources=True)
    assert len(without) == 3 and len(with_spans) < 3
    assert approx_tokens(render(with_spans, REF, "u1", OFF)) <= budget


def test_source_span_is_verbatim_and_bounded() -> None:
    msg = "Long day. " * 30 + 'My partner "Jo" asked me to come to her work party on Friday.' + " Anyway." * 30
    span = hc.source_span(msg, "u1's wife invited u1 to her work party on Friday.", 160)
    assert len(span) <= 162 and "work party" in span and '"' not in span
    assert hc.source_span("short one", "anything", 160) == "short one"


# --- dreams and the card, with their reads faked ----------------------------------------

import asyncio  # noqa: E402
import contextlib  # noqa: E402

from src import schemas  # noqa: E402
from src.config import settings  # noqa: E402
from src.utils import agent_tools as at  # noqa: E402


@contextlib.asynccontextmanager
async def no_db(*_a: Any, **_k: Any):
    yield None


async def test_dream_verify_repairs_drops_and_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(at, "tracked_db", no_db)

    async def inputs(_db, _w, _o, _d, texts, premise_ids):
        return [v.Note(t, ["m0"], ["u1 had one beer after work."]) for t in texts], [
            v.Source("m0", True, "had one beer after work")
        ]

    monkeypatch.setattr(v, "dream_inputs", inputs)
    fake_llm(monkeypatch, [
        {"note": 0, "action": "drop", "kind": "habit_from_once", "text": ""},
        {"note": 1, "action": "repair", "kind": "wider", "text": "u1 had a beer after work once."},
    ])
    obs_in = [
        schemas.ObservationInput(content="u1 drinks after every shift.", level="inductive", source_ids=["d" * 21],
                                 sources=["x"], pattern_type="behavior", confidence="high"),
        schemas.ObservationInput(content="u1 often drinks after work.", level="deductive", source_ids=["d" * 21],
                                 premises=["x"]),
        schemas.ObservationInput(content="u1 likes tea.", level="explicit"),
    ]
    kept, meta, failed = await at._verify_dream_observations(  # pyright: ignore[reportPrivateUsage]
        obs_in, workspace_name="w", observer="u1", observed="u1"
    )
    assert [o.content for o in kept] == ["u1 had a beer after work once.", "u1 likes tea."]
    assert meta == {0: {"verify": "repaired", "verify_kind": "wider", "verified_from": "u1 often drinks after work."}}
    assert len(failed) == 1 and "habit_from_once" in failed[0].error


async def test_card_lines_get_the_members_word(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings.DREAM, "CARD_OWN_WORDS", True)
    monkeypatch.setattr(at, "tracked_db", no_db)

    @dataclass
    class Doc:
        source_message_ids: list[str]

    async def query(*_a: Any, **_k: Any) -> list[Doc]:
        return [Doc(["p1"])]

    async def sources(_db, _w, _observed, ids):
        return [v.Source("m0", True, "my partner Jo")], {"p1": "m0"}

    monkeypatch.setattr(at.crud, "query_documents", query)
    monkeypatch.setattr(v, "message_sources", sources)
    fake_llm(monkeypatch, [{"note": 0, "action": "repair", "kind": "own_word", "text": "RELATIONSHIP: Partner: Jo"}])
    ctx = at.ToolContext(workspace_name="w", observer="u1", observed="u1", session_name=None,
                         current_messages=None, include_observation_ids=False, db_lock=asyncio.Lock())
    lines, note = await at._card_own_words(ctx, ["RELATIONSHIP: Wife: Jo", "IDENTITY: Name: Sam"])  # pyright: ignore[reportPrivateUsage]
    assert lines == ["RELATIONSHIP: Partner: Jo", "IDENTITY: Name: Sam"]
    assert "own words" in note


async def test_card_check_is_off_by_default() -> None:
    ctx = at.ToolContext(workspace_name="w", observer="u1", observed="u1", session_name=None,
                         current_messages=None, include_observation_ids=False, db_lock=asyncio.Lock())
    assert await at._card_own_words(ctx, ["RELATIONSHIP: Wife: Jo"]) == (["RELATIONSHIP: Wife: Jo"], "")  # pyright: ignore[reportPrivateUsage]


async def test_earlier_messages_are_shown_but_not_citable(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = fake_llm(monkeypatch, [])
    earlier = [Msg("x", "u1", "my partner Robin is great"), Msg("y", "sam", "Is your wife coming?")]
    kept, _ = await v.verify_explicit(
        [obs("u1's wife is coming.", ["b"])], BATCH[1:2], observed="u1", workspace_name="w", earlier=earlier,
    )
    assert 'id="e0" from="member"' in prompts[0] and 'id="e1" from="other"' in prompts[0]
    assert '<note n="0" cites="m0">' in prompts[0] and len(kept) == 1
