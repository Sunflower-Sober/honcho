"""Subject keys from the deriver and the tagger, subject-first supersede candidates, and the
re-judge sweep (no database)."""

import datetime as dt
import re
from typing import Any

import numpy as np
import pytest

from src.crud import subject_keys as sk
from src.crud import temporal_facts as tf
from src.crud import temporal_rejudge as rj
from src.deriver.prompts import minimal_deriver_prompt
from src.utils.representation import (
    PromptRepresentation,
    PromptRepresentationWithAgreements,
    PromptRepresentationWithAgreementsAndSubjects,
    PromptRepresentationWithSubjects,
    Representation,
    deriver_response_model,
    normalize_subject,
)

T0 = dt.datetime(2026, 3, 1, 9, 0, tzinfo=dt.UTC)


class Resp:
    def __init__(self, content: Any) -> None:
        self.content, self.input_tokens, self.output_tokens = content, 100, 10


def test_prompt_is_unchanged_when_off_and_lists_known_keys_when_on() -> None:
    off = minimal_deriver_prompt("u", "<message/>")
    assert minimal_deriver_prompt("u", "<message/>", subjects=None) == off
    assert "SUBJECT:" not in off
    on = minimal_deriver_prompt("u", "<message/>", subjects=["job", "medication: sertraline"])
    assert "SUBJECT:" in on and "job; medication: sertraline" in on
    assert "Keys already used" not in minimal_deriver_prompt("u", "<message/>", subjects=[])


def test_response_model_per_switch() -> None:
    assert deriver_response_model(False, False) is PromptRepresentation
    assert deriver_response_model(True, False) is PromptRepresentationWithAgreements
    assert deriver_response_model(False, True) is PromptRepresentationWithSubjects
    assert deriver_response_model(True, True) is PromptRepresentationWithAgreementsAndSubjects
    assert issubclass(PromptRepresentationWithAgreementsAndSubjects, PromptRepresentation)


def test_subject_is_normalized_and_saved_only_when_given() -> None:
    assert normalize_subject("  Medication:  Sertraline. ") == "medication: sertraline"
    assert normalize_subject("") == "" and normalize_subject(None) is None
    on = PromptRepresentationWithSubjects.model_validate(
        {"explicit": [{"content": "u works at a bakery", "subject": "Job", "source_indices": [0]},
                      {"content": "u felt tired", "source_indices": [0]}]})
    rep = Representation.from_prompt_representation(on, [1], ["m1"], "s", T0)
    assert [o.subject for o in rep.explicit] == ["job", ""]
    off = PromptRepresentation.model_validate({"explicit": [{"content": "u works at a bakery"}]})
    assert Representation.from_prompt_representation(off, [1], ["m1"], "s", T0).explicit[0].subject is None
    # the loose shapes still parse with the switch on
    loose = PromptRepresentationWithSubjects.model_validate({"explicit": ["u has a dog"]})
    assert loose.explicit[0].subject == ""


def test_same_subject_first() -> None:
    ids, only = tf.same_subject_first([(0.8, "far"), (0.3, "near"), (0.9, "farther")], ["v1", "near"], 2)
    assert ids == ["near", "far", "v1"] and only == 1


def _facts(specs: list[tuple[str, str | None, bool]]) -> list[rj.SweepFact]:
    return [rj.SweepFact(f"f{i}", text, T0 + dt.timedelta(days=i), T0 + dt.timedelta(days=i), subject=s,
                         agreement=a) for i, (text, s, a) in enumerate(specs)]


def _vecs(n: int, close: dict[int, int] | None = None) -> np.ndarray:
    """Orthogonal unit vectors (distance 1) except pairs in ``close`` (j -> i: j near i)."""
    v = np.eye(max(n, 2), dtype=np.float32)[:n]
    for j, i in (close or {}).items():
        v[j] = 0.9 * v[i] + 0.1 * v[j]
        v[j] /= np.linalg.norm(v[j])
    return v


def test_sweep_candidates_take_same_subject_whatever_the_distance() -> None:
    facts = _facts([("u works at the bakery", "job", False), ("u has a dog", "pet: rex", False),
                    ("u got fired", "job", False), ("coach checks in Mondays", None, True)])
    vecs = _vecs(4)
    open_ = [True] * 4
    assert rj.sweep_candidates(2, facts, vecs, open_, subject_candidates=0) == ([], 0)
    assert rj.sweep_candidates(2, facts, vecs, open_, subject_candidates=8) == ([0], 1)
    open_[0] = False  # closed earlier in the sweep: no longer a candidate
    assert rj.sweep_candidates(2, facts, vecs, open_, subject_candidates=8) == ([], 0)
    # an agreement never gets a fact as a candidate, even a near one
    assert rj.sweep_candidates(3, facts, _vecs(4, {3: 1}), [True] * 4, subject_candidates=8) == ([], 0)


async def test_rejudge_dry_run_counts_closes_in_said_order() -> None:
    facts = _facts([("u works at the bakery", "job", False), ("u has a dog named Rex", "pet: rex", False),
                    ("u got fired from the bakery", "job", False), ("u started at the library", "job", False)])
    vecs = _vecs(4)
    prompts: list[str] = []

    async def judge(prompt: str, _max: int) -> Resp:
        prompts.append(prompt)
        return Resp(tf.SupersedeOutput(closes=[tf.SupersedeChoice(new=1, old=[1])]))

    res = await rj.rejudge_facts("u", facts, vecs, subject_candidates=8, concurrency=1, calls_per_minute=0,
                                 judge=judge)
    # f2 closes f0 (job); f3 then has only f2 as a same-subject open candidate and closes it
    assert [(c.closed, c.closer, c.via_subject) for c in res.closes] == [("f0", "f2", True), ("f2", "f3", True)]
    assert res.calls == 2 and res.judged == 2 and len(prompts) == 2
    assert "u got fired from the bakery" in prompts[0] and "u works at the bakery" in prompts[0]
    assert "dog" not in prompts[0]


async def test_rejudge_history_closes_the_new_fact_and_max_calls_stops() -> None:
    facts = _facts([("u lives in York", "home", False), ("u lived in Leeds", "home", False)])
    facts[1].valid_from = T0 - dt.timedelta(days=400)  # about an earlier time

    async def judge(prompt: str, _max: int) -> Resp:
        return Resp(tf.SupersedeOutput(closes=[tf.SupersedeChoice(new=1, old=[1])]))

    res = await rj.rejudge_facts("u", facts, _vecs(2), subject_candidates=8, calls_per_minute=0, judge=judge)
    assert [(c.closed, c.closer, c.history) for c in res.closes] == [("f1", "f0", True)]
    stopped = await rj.rejudge_facts("u", facts, _vecs(2), subject_candidates=8, calls_per_minute=0,
                                     judge=judge, max_calls=0)
    assert stopped.calls == 0 and stopped.stopped_at_max_calls and not stopped.closes


async def test_rejudge_failed_call_closes_nothing() -> None:
    facts = _facts([("u works at the bakery", "job", False), ("u got fired", "job", False)])

    async def judge(prompt: str, _max: int) -> Resp:
        raise RuntimeError("down")

    res = await rj.rejudge_facts("u", facts, _vecs(2), subject_candidates=8, calls_per_minute=0, judge=judge)
    assert res.failed_calls == 1 and not res.closes


async def test_tagger_reuses_keys_from_earlier_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []

    async def call(**kw: Any) -> Resp:
        prompts.append(kw["prompt"])
        n = len(re.findall(r"^F\d+:", kw["prompt"], re.M))
        return Resp(sk.SubjectTags(subjects=[sk.SubjectTag(n=i + 1, subject="Job" if i == 0 else "")
                                             for i in range(max(n, 1))]))

    monkeypatch.setattr(sk, "honcho_llm_call", call)
    facts = [(f"id{i}", f"fact {i}") for i in range(5)]
    res = await sk.tag_subjects("u", facts, ["partner"], batch=2)
    assert res.calls == 3 and res.subjects["id0"] == "job" and res.subjects["id1"] == ""
    def keys_line(p: str) -> str:
        return next(line for line in p.splitlines() if line.startswith("Keys already used"))

    assert keys_line(prompts[0]).endswith("partner")
    assert keys_line(prompts[1]).endswith("partner; job") or keys_line(prompts[1]).endswith("job; partner")
