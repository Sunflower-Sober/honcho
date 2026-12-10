"""sam-agreements: agreements between the coach and the member, from the deriver to recall."""

import datetime as dt
import json
from dataclasses import dataclass
from typing import Any

import pytest

from src.config import settings
from src.crud import hybrid_context as hc
from src.crud import temporal_facts as tf
from src.crud.hybrid_context import Item, render, select_items
from src.deriver import verify as v
from src.deriver.prompts import minimal_deriver_prompt
from src.llm.structured_output import (
    empty_structured_output,
    repair_response_model_json,
)
from src.utils.representation import (
    ExplicitObservation,
    PromptRepresentationWithAgreements,
    Representation,
)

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


def fake_llm(monkeypatch: pytest.MonkeyPatch, by_mode: dict[str, list[dict[str, Any]]]) -> list[str]:
    """The verify call answers with ``by_mode[mode]``; the mode is read from the prompt."""
    prompts: list[str] = []

    async def call(**kw: Any) -> Resp:
        prompts.append(kw["prompt"])
        mode = "agreement" if "states an agreement between" in kw["prompt"] else "explicit"
        return Resp(v.VerifyOutput(fixes=[v.Fix(**f) for f in by_mode.get(mode, [])]))

    monkeypatch.setattr(v, "honcho_llm_call", call)
    return prompts


def obs(text: str, cites: list[str], kind: str | None = None) -> ExplicitObservation:
    return ExplicitObservation(content=text, created_at=T0, message_ids=[1], source_message_ids=cites,
                               fact_kind=kind, agreement_type="promise" if kind else None)


BATCH = [
    Msg("a", "sam", "Want me to check in with you Friday morning before the interview?"),
    Msg("b", "u1", "Yes please, that would help. And please don't call me buddy."),
    Msg("c", "sam", "Would you like to try box breathing when cravings hit?"),
    Msg("d", "u1", "Not really, breathing stuff never works for me."),
]


def test_prompt_is_unchanged_when_off() -> None:
    off = minimal_deriver_prompt("u1", "<m/>", "be kind")
    assert "AGREEMENTS" not in off and "agreements" not in off
    on = minimal_deriver_prompt("u1", "<m/>", "be kind", agreements=True)
    assert "AGREEMENTS:" in on and on.replace(hc_rules(on), "") == off


def hc_rules(prompt: str) -> str:
    start = prompt.index("AGREEMENTS:")
    end = prompt.index("leave `agreements` empty.") + len("leave `agreements` empty.") + 2
    return prompt[start:end]


def test_agreements_become_tagged_explicit_facts() -> None:
    out = PromptRepresentationWithAgreements.model_validate({
        "explicit": [{"source_indices": [1], "content": "u1 has an interview on Friday."}],
        "agreements": [
            {"source_indices": [0, 1], "type": "promise",
             "content": "The coach promised to check in with u1 on Friday morning, and u1 agreed."},
            {"source_indices": [9], "type": "style", "content": "   "},
        ],
    })
    rep = Representation.from_prompt_representation(out, [1], ["a", "b", "c", "d"], "s", T0)
    assert [o.fact_kind for o in rep.explicit] == [None, "agreement"]
    assert rep.explicit[1].source_message_ids == ["a", "b"] and rep.explicit[1].agreement_type == "promise"


def test_structured_output_treats_the_subclass_as_the_deriver_model() -> None:
    raw = '{"explicit": [], "agreements": [{"source_indices": [0], "type": "style", "content": "x"}'
    got = repair_response_model_json(raw, PromptRepresentationWithAgreements, "m")
    assert isinstance(got, PromptRepresentationWithAgreements) and got.agreements[0].content == "x"
    assert isinstance(empty_structured_output(PromptRepresentationWithAgreements), PromptRepresentationWithAgreements)


async def test_agreements_get_their_own_verify_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = fake_llm(monkeypatch, {
        "agreement": [
            {"note": 1, "action": "drop", "kind": "not_agreed", "text": ""},
            {"note": 2, "action": "repair", "kind": "own_word", "text": "u1 asked not to be called buddy."},
        ],
    })
    batch = [
        obs("u1 has an interview on Friday.", ["a", "b"]),
        obs("The coach promised to check in with u1 on Friday morning, and u1 agreed.", ["a", "b"], "agreement"),
        obs("u1 and the coach agreed u1 will use box breathing for cravings.", ["c", "d"], "agreement"),
        obs("u1 asked the coach not to call them buddy.", ["b"], "agreement"),
        obs("The coach promised to send u1 a reading list.", ["a"], "agreement"),  # no member cite
    ]
    kept, stats = await v.verify_explicit(batch, BATCH, observed="u1", workspace_name="w")
    assert len(prompts) == 2  # one call per mode
    ag = next(p for p in prompts if "states an agreement between" in p)
    assert 'from="other"' in ag and "check in with you Friday" in ag  # the coach's words are shown
    assert "own_word" not in ag.split("Notes:")[0]
    assert [k.content for k in kept] == [
        "u1 has an interview on Friday.",
        "The coach promised to check in with u1 on Friday morning, and u1 agreed.",
        "u1 asked the coach not to call them buddy.",  # an own_word repair is refused for agreements
    ]
    assert [k.fact_kind for k in kept] == [None, "agreement", "agreement"]
    assert stats.dropped == 2 and stats.kinds == {"not_agreed": 1, v.NO_MEMBER_CITE: 1}


async def test_grouped_mode_saves_agreements_pending_with_no_call(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = fake_llm(monkeypatch, {})
    kept, stats = await v.verify_explicit(
        [obs("The coach promised to check in with u1 on Friday morning.", ["a", "b"], "agreement")],
        BATCH, observed="u1", workspace_name="w", call=False,
    )
    assert prompts == [] and stats.pending == 1 and kept[0].verify == "pending"


def pend(i: str, text: str, agreement: bool) -> tf.Pending:
    return tf.Pending(i, text, REF, REF, None, agreement=agreement)


def test_supersede_prompt_explains_agreements_only_when_present() -> None:
    old = [tf.Old("o1", "The coach promised a check-in every Monday.", REF, REF, agreement=True)]
    on = tf.supersede_prompt("u1", [pend("n1", "u1 asked the coach to stop the Monday check-ins.", True)], old)
    assert "[agreement] u1 asked the coach" in on and "An agreement only ever closes an agreement." in on
    plain = tf.supersede_prompt("u1", [pend("n1", "u1 lives in Leeds.", False)],
                                [tf.Old("o1", "u1 lives in York.", REF, REF)])
    assert "[agreement]" not in plain and "only ever closes" not in plain


class _Rows:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[Any, ...]]:
        return self._rows


class KindDB:
    def __init__(self, kinds: dict[str, str | None]) -> None:
        self.kinds = kinds

    async def execute(self, stmt: Any, *_a: Any, **_k: Any) -> _Rows:
        return _Rows(list(self.kinds.items()))


async def test_candidates_keep_to_their_own_kind() -> None:
    pending = [pend("n1", "agreement row", True), pend("n2", "fact row", False)]
    old_by_id = {c: tf.Old(c, c, REF, REF) for c in ("a1", "f1", "f2")}
    per_new = [["a1", "f1"], ["a1", "f2"]]
    kept = await tf._same_kind(KindDB({"a1": "agreement", "f1": None, "f2": None}), "t", "w",  # pyright: ignore[reportArgumentType]
                               pending, per_new, old_by_id)
    assert kept == [["a1"], ["f2"]]
    assert set(old_by_id) == {"a1", "f2"} and old_by_id["a1"].agreement and not old_by_id["f2"].agreement


def item(i: str, text: str, *, agreement: bool = False, valid_to: dt.datetime | None = None, score: float = 1.0) -> Item:
    return Item("fact", i, text, dt.datetime(2026, 3, 10, tzinfo=dt.UTC), score, valid_to, agreement=agreement)


def test_current_agreements_render_first_in_their_own_section() -> None:
    items = [
        item("f1", "u1 works night shifts."),
        item("a1", "u1 asked the coach to call them Jo.", agreement=True),
        item("a0", "The coach promised Monday check-ins.", agreement=True,
             valid_to=dt.datetime(2026, 3, 12, tzinfo=dt.UTC)),
    ]
    out = render(select_items(items, [], 2000, REF, "u1"), REF, "u1")
    lines = out.splitlines()
    assert lines[0].startswith("Agreed between u1 and the coach") and "call them Jo" in lines[1]
    assert "Monday check-ins" in out.split("Earlier facts")[1]  # a closed agreement is history


async def test_pin_agreements_puts_them_on_top(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings.TEMPORAL, "RECALL_AGREEMENTS", 2)

    class DB:
        sql = ""

        async def execute(self, stmt: Any, *_a: Any, **_k: Any) -> _Rows:
            from sqlalchemy.dialects import postgresql

            DB.sql = str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
            return _Rows([("a2",), ("a1",)])

    scores = {"f1": 0.5, "f2": 0.2}
    await hc._pin_agreements(DB(), "w", "o", "u1", REF, scores)  # pyright: ignore[reportArgumentType]
    assert "fact_kind" in DB.sql and "valid_to IS NULL" in DB.sql
    assert sorted(scores, key=lambda k: -scores[k])[:2] == ["a2", "a1"]
    monkeypatch.setattr(settings.TEMPORAL, "RECALL_AGREEMENTS", 0)
    before = dict(scores)
    await hc._pin_agreements(None, "w", "o", "u1", REF, scores)  # pyright: ignore[reportArgumentType]
    assert scores == before
    json.dumps(scores)
