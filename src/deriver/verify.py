"""Check stored facts against the member's own words.

The deriver rewrites what a member said into short facts, and the rewrite is sometimes not exact: a
partner becomes a wife, an invitation becomes a visit, the day of the message becomes the day of the
event, one evening becomes a habit, the coach's guess becomes the member's fact. This module checks
each new fact against the messages it cites, with one cheap model call per pass, and keeps it,
repairs it with the smallest edit back to what was said, or drops it.

Three callers, each behind its own switch:
- the deriver, after each batch (``DERIVER_VERIFY_ENABLED``): ``verify_explicit``;
- dreams, for every deductive or inductive conclusion (``DREAM_VERIFY_ENABLED``), against its
  premises and the member messages those cite: ``verify_notes(mode="dream")``;
- card writes (``DREAM_CARD_OWN_WORDS``): the member's own word for a person, relation or
  label: ``verify_notes(mode="card")``.

A failed call never loses a fact: the facts are saved marked ``pending`` and
``verify_pending`` checks them on a later deriver pass.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from inspect import cleandoc
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.config import ConfiguredModelSettings, settings
from src.llm import honcho_llm_call
from src.llm.types import LLMTelemetryContext
from src.telemetry.events.llm import CallPurpose

logger = logging.getLogger(__name__)

Mode = Literal["explicit", "dream", "card", "agreement"]
Action = Literal["keep", "repair", "drop"]

# Kinds the model may name. They follow the fidelity metric's kinds (GROUND-TRUTH/FIDELITY),
# in this prompt's own words.
KINDS = (
    "added_detail",
    "coach_words",
    "habit_from_once",
    "link_not_made",
    "wider",
    "wrong_person",
    "wrong_value",
    "wrong_time",
    "hope_as_fact",
    "own_word",
)
# sam-agreements: the kinds the agreement mode may name. No own_word and no coach_words: an
# agreement rests on the coach's words by design, and its wording is the two sides', not the
# member's alone.
AGREEMENT_KINDS = (
    "not_agreed",
    "invented",
    "wrong_side",
    "added_detail",
    "wrong_value",
    "wrong_time",
    "wrong_person",
)
NO_MEMBER_CITE = (
    "no_member_cite"  # dropped without a call: cites no message of the member
)

_TAG = re.compile(r"<(?=/?(message|note|premise)\b)", re.IGNORECASE)


def _safe(text: str) -> str:
    """Neutralise a tag inside quoted text, so a message cannot close its own element."""
    return _TAG.sub("&lt;", text)


@dataclass
class Source:
    """One message shown to the checker."""

    key: str  # "m3": what notes cite
    member: bool  # written by the member (the observed peer)
    text: str
    time: datetime | None = None


@dataclass
class Note:
    """One fact to check."""

    text: str
    cites: list[str] = field(default_factory=list)  # Source keys
    premises: list[str] = field(
        default_factory=list
    )  # dream mode: the facts it rests on


@dataclass
class Outcome:
    action: Action
    text: str  # the text to store (the repaired one on repair)
    kind: str | None = None


@dataclass
class VerifyResult:
    outcomes: list[Outcome]
    failed: bool = False  # the call failed: every outcome is "keep", and unchecked
    called: bool = False
    input_tokens: int = 0
    output_tokens: int = 0

    def count(self, action: Action) -> int:
        return sum(o.action == action for o in self.outcomes)


class Fix(BaseModel):
    note: int = Field(description="The n of the note")
    action: Literal["repair", "drop"]
    kind: str = Field(description="One of the kinds listed in the instructions")
    text: str = Field(
        default="", description="repair: the whole corrected note; drop: empty"
    )


class VerifyOutput(BaseModel):
    fixes: list[Fix] = Field(
        default_factory=list,
        description="Only the notes to repair or drop; every other note is kept as written",
    )


_RULES = {
    "explicit": """
        Each note below was written by a model from the chat above. For each note, read the
        messages it cites (and the messages just before them) and decide whether everything in
        the note is something {peer} actually said. Messages whose id starts with "e" came
        earlier in the chat: notes do not cite them, but they show what {peer} meant and which
        words {peer} uses.

        Keep a note (leave it out of your answer) when everything in it is in {peer}'s own
        words. A note may be shorter than the words or say them differently. An absolute date
        worked out from the message time ("tomorrow" said on 3 May -> 4 May) is fine. A "yes"
        or a chosen option from {peer} counts as saying what the question or option said,
        except the coach's word for a person or relation: when {peer} named that person in
        their own words (partner, a name), keep {peer}'s word, never the coach's (wife).

        Repair a note when one part of it goes beyond the words, and give the whole note back
        with the smallest change that makes it true to them:
        - added_detail: a who, what, how many, where, when or why that {peer} did not say;
        - coach_words: the part comes from the coach's or the app's message, not from {peer};
        - habit_from_once: a habit, pattern, trigger or trait made from one occasion;
        - link_not_made: a "because", "after", "so" or "to" joining two things {peer} did not join;
        - wider: one becomes many, once becomes often, one person becomes the family;
        - wrong_person: the note is about someone else, or the subject is wrong;
        - wrong_value: a number, name, place or state that differs from the words;
        - wrong_time: a date or tense the messages do not give: a plan or invitation stated as
          done, the day {peer} told it stated as the day it happened;
        - hope_as_fact: a hope, plan, guess or mood stated as fact;
        - own_word: {peer} used one word for a person or a label (partner, girlfriend,
          sponsor, "my ex") and the note uses another (wife, friend, therapist): put {peer}'s
          word back.

        Drop a note when nothing in it rests on {peer}'s own words, or when repairing it would
        leave nothing worth keeping. Name the kind for every repair and drop.
        Never add anything to a note that the messages do not hold.

        A normal rewording is not an error, so leave it alone: a pronoun ("his friend" for
        "my friend"), "children" for "kids", "home" for "place", the full name of someone the
        messages name, or a reason that {peer} gave in other words. Repair only a part that
        changes what the note claims, and keep every part that {peer} did say: a repair that
        removes who a person is to {peer}, who a thing is with or for, an amount, or what a
        thing helped with, loses a true detail. Keep an absolute date or year that the note
        worked out from the message time ("last night" said on 5 Nov is 4 Nov); never turn it
        back into a relative word ("this week", "last night") and never drop its year.""",
    "dream": """
        Each note below is a conclusion a model drew from earlier facts about {peer} (its
        premises, listed inside the note) and from {peer}'s messages above that those premises
        cite. Decide whether the premises, read with {peer}'s own words, hold the note as it
        is stated.

        Keep a note (leave it out of your answer) when they do. Repair it, giving the whole
        note back with the smallest change, when one part goes beyond them; drop it when they
        do not support it at all. Kinds:
        - habit_from_once: a habit, pattern, trigger or trait made from one occasion;
        - link_not_made: a cause or link between two things that neither the premises nor
          {peer} make;
        - wider: one becomes many, once becomes often, one person becomes the family;
        - added_detail: a detail no premise and no message holds;
        - coach_words: the support is only something the coach or the app said;
        - wrong_person, wrong_value, wrong_time: a person, value or time that differs;
        - hope_as_fact: a hope, plan, guess or mood stated as fact;
        - own_word: {peer}'s own word for a person or label was replaced by another.
        Never add anything to a note that the premises and messages do not hold.""",
    "agreement": """
        Each note below states an agreement between {peer} and the coach (from="other"): how
        {peer} asked to be spoken to, something the coach promised to do for {peer}, or a
        technique or plan the two made together. A model wrote each note from the chat above.
        For each note, read the messages it cites (and the messages just before them) and decide
        whether both sides really settled it: {peer} asked for it, or the coach offered or
        promised it and {peer} accepted in words that agree or by using it. Messages whose id
        starts with "e" came earlier in the chat and show what was meant.

        Keep a note (leave it out of your answer) when the messages hold it. The note may say
        it in other words, and an absolute date worked out from the message time is fine.

        Drop a note when:
        - not_agreed: the coach suggested or offered it and {peer} declined it, put it off,
          ignored it, or only acknowledged it ("ok", "thanks", "maybe");
        - invented: no message holds such a request, offer or promise.
        Repair a note, giving the whole note back with the smallest change that makes it true
        to the messages, when one part goes beyond them:
        - wrong_side: it says {peer} promised what the coach promised, or the reverse;
        - added_detail: a time, step, name or condition nobody said;
        - wrong_value, wrong_time, wrong_person: a value, time or person that differs from
          the messages.
        Keep the note's wording otherwise: do not change who said it into {peer}'s own words,
        and do not remove the coach from it. Name the kind for every repair and drop.
        Never add anything to a note that the messages do not hold.""",
    "card": """
        Each note below is a line of {peer}'s profile card. Check only the words for people,
        relations and labels in it (partner, wife, girlfriend, sponsor, counsellor, "my ex",
        a job title, the name of a group). When {peer}'s messages above use one word and the
        line uses a different one, repair the line with {peer}'s word and change nothing else
        (kind own_word). When the messages do not mention it, leave the line as it is. Never
        drop a line and never change anything but such a word.""",
}


# DERIVER_INFERENCE_LEVEL: what the explicit check also enforces at each level.
_LEVEL_RULES = {
    "L0": """
        Also repair, kind unsettled_referent: the note names who a "she", "he", "they" or "it" is,
        or gives a relation or name, that the cited message of {peer} does not hold; put back
        {peer}'s own word. And repair as habit_from_once any habit, pattern, count of occasions
        or trait that {peer} did not state in words ("always", "every Friday").""",
    "L1": """
        Also repair, kind unsettled_referent: the note names who a "she", "he", "they" or "it" is
        when {peer}'s own messages (cited or earlier) do not make it plain (two people of that
        kind came up, or none was named, or only the coach named them); put back {peer}'s word.
        A name that {peer}'s own messages make plain is fine. Repair as habit_from_once any
        habit, pattern, count of occasions or trait that {peer} did not state in words.""",
    "L2": """
        Also repair, kind unsettled_referent: the note names who a "she", "he", "they" or "it" is
        when {peer}'s own messages (cited or earlier) do not make it plain (two people of that
        kind came up, or none was named, or only the coach named them); put back {peer}'s word.
        A name that {peer}'s own messages make plain is fine. A count of occasions ("said on 3
        occasions that ...") is fine when the cited messages of {peer} each report one; repair a
        wrong count (wrong_value). Repair as habit_from_once a habit, trait or "often" made from
        occasions, and any pattern from one occasion.""",
}


def verify_prompt(
    peer: str, mode: Mode, sources: Sequence[Source], notes: Sequence[Note]
) -> str:
    """The checker's prompt: the messages, the rules for ``mode``, then the notes."""
    msgs: list[str] = []
    for s in sources:
        who = "member" if s.member else "other"
        when = f' time="{s.time.strftime("%Y-%m-%d %H:%M")}"' if s.time else ""
        msgs.append(
            f'<message id="{s.key}" from="{who}"{when}>{_safe(s.text)}</message>'
        )
    rendered: list[str] = []
    for n, note in enumerate(notes):
        cites = f' cites="{" ".join(note.cites)}"' if note.cites else ""
        if note.premises:
            prem = "".join(f"<premise>{_safe(p)}</premise>" for p in note.premises)
            rendered.append(f'<note n="{n}"{cites}>{_safe(note.text)}{prem}</note>')
        else:
            rendered.append(f'<note n="{n}"{cites}>{_safe(note.text)}</note>')
    rules = cleandoc(_RULES[mode].format(peer=peer))
    level = settings.DERIVER.INFERENCE_LEVEL
    if mode == "explicit" and level in _LEVEL_RULES:
        rules += "\n\n" + cleandoc(_LEVEL_RULES[level].format(peer=peer))
    return (
        f'Messages from a chat between {peer} (from="member") and a recovery coach or the '
        + 'app (from="other"):\n<messages>\n'
        + "\n".join(msgs)
        + f"\n</messages>\n\n{rules}\n\nNotes:\n<notes>\n"
        + "\n".join(rendered)
        + "\n</notes>\n\n"
        + 'Answer in JSON: {"fixes": [{"note": n, "action": "repair" | "drop", "kind": ..., '
        + '"text": the whole repaired note, or "" for a drop}]}. List only the notes you repair '
        + 'or drop; {"fixes": []} when every note holds.'
    )


def _model_config() -> ConfiguredModelSettings:
    return settings.DERIVER.VERIFY_MODEL_CONFIG or settings.DERIVER.MODEL_CONFIG


_PURPOSE = {
    "explicit": CallPurpose.DERIVER_VERIFY,
    "dream": CallPurpose.DREAM_VERIFY,
    "card": CallPurpose.DREAM_CARD_WORDS,
    "agreement": CallPurpose.DERIVER_VERIFY,
}


async def verify_notes(
    peer: str,
    notes: Sequence[Note],
    sources: Sequence[Source],
    *,
    mode: Mode,
    workspace_name: str,
    observer: str | None = None,
    call: bool = True,
) -> VerifyResult:
    """Keep, repair or drop each note. Explicit notes citing no member message are dropped
    without a call. A failed call keeps every remaining note and sets ``failed``; so does
    ``call=False`` (grouped mode: the rest wait for a later grouped call), without the call."""
    member_keys = {s.key for s in sources if s.member}
    outcomes: list[Outcome | None] = [None] * len(notes)
    to_check: list[int] = []
    for i, note in enumerate(notes):
        if mode in ("explicit", "agreement") and not (set(note.cites) & member_keys):
            outcomes[i] = Outcome("drop", note.text, NO_MEMBER_CITE)
        else:
            to_check.append(i)
    result = VerifyResult(outcomes=[])
    if to_check and not call:
        result.failed = True
        for i in to_check:
            outcomes[i] = Outcome("keep", notes[i].text)
    elif to_check:
        checked = [notes[i] for i in to_check]
        prompt = verify_prompt(peer, mode, sources, checked)
        try:
            response = await honcho_llm_call(
                model_config=_model_config(),
                prompt=prompt,
                max_tokens=settings.DERIVER.VERIFY_MAX_OUTPUT_TOKENS,
                response_model=VerifyOutput,
                json_mode=True,
                enable_retry=True,
                retry_attempts=2,
                trace_name=f"fact_verify_{mode}",
                telemetry=LLMTelemetryContext(
                    workspace_name=workspace_name,
                    call_purpose=_PURPOSE[mode].value,
                    parent_category="representation" if mode in ("explicit", "agreement") else "dream",
                    agent_type="deriver" if mode in ("explicit", "agreement") else "dreamer",
                    observers=[observer] if observer else [],
                    observed=peer,
                ),
            )
            if not isinstance(response.content, VerifyOutput):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(f"verify returned {type(response.content).__name__}")
            result.called = True
            result.input_tokens = response.input_tokens
            result.output_tokens = response.output_tokens
            fixes: dict[int, Fix] = {}
            for fix in response.content.fixes:
                if 0 <= fix.note < len(checked) and fix.note not in fixes:
                    fixes[fix.note] = fix
            for j, i in enumerate(to_check):
                outcomes[i] = _apply(notes[i], fixes.get(j), mode)
        except Exception:  # noqa: BLE001 - a failed check must not lose facts
            logger.warning(
                "fact verify (%s) failed for %d notes in %s; kept unchecked",
                mode,
                len(to_check),
                workspace_name,
                exc_info=True,
            )
            result.failed = True
            for i in to_check:
                outcomes[i] = Outcome("keep", notes[i].text)
    result.outcomes = [o for o in outcomes if o is not None]
    return result


def _apply(note: Note, fix: Fix | None, mode: Mode) -> Outcome:
    if fix is None:
        return Outcome("keep", note.text)
    if mode == "agreement":
        kind = fix.kind if fix.kind in AGREEMENT_KINDS else "other"
        if fix.kind in ("own_word", "coach_words"):
            # Agreements never get the member's-own-words repair.
            return Outcome("keep", note.text)
    else:
        kind = fix.kind if fix.kind in KINDS else "other"
    if mode == "card":
        # The card mode may only change a word; a drop or an empty answer keeps the line.
        text = fix.text.strip()
        if fix.action != "repair" or not text or text == note.text:
            return Outcome("keep", note.text)
        return Outcome("repair", text, "own_word")
    if fix.action == "drop":
        return Outcome("drop", note.text, kind)
    text = fix.text.strip()
    if not text or text == note.text.strip():
        return Outcome("keep", note.text)
    return Outcome("repair", text, kind)


# --- the deriver's pass ---------------------------------------------------------------


@dataclass
class PassStats:
    """One verify pass, for the PERFORMANCE line and the cost measure."""

    facts: int = 0
    kept: int = 0
    repaired: int = 0
    dropped: int = 0
    pending: int = 0  # the call failed: saved unchecked, a later pass checks them
    input_tokens: int = 0
    output_tokens: int = 0
    kinds: dict[str, int] = field(default_factory=dict)


def apply_outcomes(
    observations: Sequence[Any], result: VerifyResult
) -> tuple[list[Any], PassStats]:
    """The observations to save, with their verify fields set, in the same order."""
    stats = PassStats(
        facts=len(observations),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )
    kept: list[Any] = []
    for obs, out in zip(observations, result.outcomes, strict=True):
        if out.kind:
            stats.kinds[out.kind] = stats.kinds.get(out.kind, 0) + 1
        if out.action == "drop":
            stats.dropped += 1
            continue
        if out.action == "repair":
            stats.repaired += 1
            kept.append(
                obs.model_copy(
                    update={
                        "content": out.text,
                        "verify": "repaired",
                        "verify_kind": out.kind,
                        "verified_from": obs.content,
                    }
                )
            )
            continue
        if result.failed:
            stats.pending += 1
            kept.append(obs.model_copy(update={"verify": "pending"}))
        else:
            stats.kept += 1
            kept.append(obs.model_copy(update={"verify": "kept"}))
    return kept, stats


async def verify_explicit(
    observations: Sequence[Any],
    messages: Sequence[Any],
    *,
    observed: str,
    workspace_name: str,
    observer: str | None = None,
    earlier: Sequence[Any] = (),
    call: bool = True,
) -> tuple[list[Any], PassStats]:
    """Check one deriver batch's explicit observations against the batch's messages.

    ``observations`` are ``ExplicitObservation`` (content, source_message_ids);
    ``messages`` are the batch's ``models.Message`` rows in prompt order; ``earlier`` the
    messages just before the batch (``earlier_messages``), shown so the checker reads a short
    live-turn batch the way the chat reads, as the metric's checker does.
    """
    key_of: dict[str, str] = {}
    sources: list[Source] = []
    for idx, msg in enumerate(earlier):
        sources.append(
            Source(f"e{idx}", msg.peer_name == observed, msg.content, msg.created_at)
        )
    for idx, msg in enumerate(messages):
        key = f"m{idx}"
        key_of[msg.public_id] = key
        sources.append(
            Source(key, msg.peer_name == observed, msg.content, msg.created_at)
        )
    notes = [
        Note(o.content, [key_of[m] for m in o.source_message_ids if m in key_of])
        for o in observations
    ]
    # sam-agreements: agreements are checked in their own mode, against both sides' words.
    groups: dict[Mode, list[int]] = {"explicit": [], "agreement": []}
    for i, o in enumerate(observations):
        is_agreement = getattr(o, "fact_kind", None) == "agreement"
        groups["agreement" if is_agreement else "explicit"].append(i)
    outcomes: list[Outcome | None] = [None] * len(observations)
    result = VerifyResult(outcomes=[])
    for mode, idx in groups.items():
        if not idx:
            continue
        r = await verify_notes(
            observed,
            [notes[i] for i in idx],
            sources,
            mode=mode,
            workspace_name=workspace_name,
            observer=observer,
            call=call,
        )
        result.failed = result.failed or r.failed
        result.called = result.called or r.called
        result.input_tokens += r.input_tokens
        result.output_tokens += r.output_tokens
        for i, out in zip(idx, r.outcomes, strict=True):
            outcomes[i] = out
    result.outcomes = [o for o in outcomes if o is not None]
    return apply_outcomes(observations, result)


# --- the evidence for stored facts (pending pass, dreams, card) -------------------------

CONTEXT_BEFORE = 2  # messages shown before each cited one, as the deriver saw them


async def earlier_messages(
    workspace_name: str, session_name: str, first_id: int, n: int | None = None
) -> list[Any]:
    """The DERIVER_VERIFY_CONTEXT_MESSAGES messages of the session before ``first_id``, oldest
    first: a batch can be one short message, and a note that rests on the turn before ("days"
    answering "nights or days?" about the new job) can only be checked with it."""
    from sqlalchemy import select  # noqa: PLC0415

    from src import models  # noqa: PLC0415
    from src.dependencies import tracked_db  # noqa: PLC0415

    if n is None:
        n = settings.DERIVER.VERIFY_CONTEXT_MESSAGES
    if not n:
        return []
    M = models.Message
    async with tracked_db("fact_verify.earlier", read_only=True) as db:
        rows = (
            (
                await db.execute(
                    select(M)
                    .where(
                        M.tenant_id == models.scoped_tenant_id(),
                        M.workspace_name == workspace_name,
                        M.session_name == session_name,
                        M.id < first_id,
                    )
                    .order_by(M.id.desc())
                    .limit(n)
                )
            )
            .scalars()
            .all()
        )
        # Plain copies made inside the session: the ORM rows expire when it closes, and a caller
        # reading m.content afterwards raised DetachedInstanceError on every batch , so the deriver
        # ran without the earlier messages.
        from types import SimpleNamespace  # noqa: PLC0415

        cols = ("id", "public_id", "session_name", "workspace_name", "peer_name", "content", "created_at", "token_count")
        return [SimpleNamespace(**{k: getattr(r, k) for k in cols}) for r in reversed(rows)]


async def message_sources(
    db: Any,
    workspace_name: str,
    observed: str,
    message_ids: Sequence[str],
    before: int = CONTEXT_BEFORE,
) -> tuple[list[Source], dict[str, str]]:
    """The cited messages with the ``before`` messages of the session before each (shared
    when they overlap), in chat order, and the key of each cited public id."""
    from sqlalchemy import select  # noqa: PLC0415

    from src import models  # noqa: PLC0415

    M = models.Message
    ids = list(dict.fromkeys(message_ids))
    if not ids:
        return [], {}
    cited = (
        (
            await db.execute(
                select(M).where(
                    M.tenant_id == models.scoped_tenant_id(),
                    M.workspace_name == workspace_name,
                    M.public_id.in_(ids),
                )
            )
        )
        .scalars()
        .all()
    )
    rows: dict[int, Any] = {m.id: m for m in cited}
    for m in cited:
        prev = (
            (
                await db.execute(
                    select(M)
                    .where(
                        M.tenant_id == models.scoped_tenant_id(),
                        M.workspace_name == workspace_name,
                        M.session_name == m.session_name,
                        M.id < m.id,
                    )
                    .order_by(M.id.desc())
                    .limit(before)
                )
            )
            .scalars()
            .all()
        )
        for b in prev:
            rows.setdefault(b.id, b)
    sources: list[Source] = []
    key_of: dict[str, str] = {}
    for n, m in enumerate(sorted(rows.values(), key=lambda r: r.id)):
        key = f"m{n}"
        key_of[m.public_id] = key
        sources.append(Source(key, m.peer_name == observed, m.content, m.created_at))
    return sources, key_of


async def dream_inputs(
    db: Any,
    workspace_name: str,
    observer: str,
    observed: str,
    texts: Sequence[str],
    premise_ids: Sequence[Sequence[str]],
) -> tuple[list[Note], list[Source]]:
    """Notes for dream conclusions: each with its premises' text, citing the member messages
    those premises cite (an explicit premise) and the messages before them."""
    from src import crud  # noqa: PLC0415

    all_ids = list(dict.fromkeys(i for ids in premise_ids for i in ids))
    premises = {
        d.id: d
        for d in await crud.fetch_documents_by_ids(
            db, workspace_name, observer, observed, all_ids
        )
    }
    msg_ids = [m for d in premises.values() for m in (d.source_message_ids or [])]
    sources, key_of = await message_sources(db, workspace_name, observed, msg_ids)
    notes: list[Note] = []
    for text, ids in zip(texts, premise_ids, strict=True):
        docs = [premises[i] for i in ids if i in premises]
        cites = [
            key_of[m] for d in docs for m in (d.source_message_ids or []) if m in key_of
        ]
        notes.append(Note(text, list(dict.fromkeys(cites)), [d.content for d in docs]))
    return notes, sources


CLAIM_TIMEOUT_SECONDS = 600  # a claim older than this (a crashed worker) is taken again
OPEN = (
    "pending",
    "checking",
)  # the states the partial index ix_documents_verify_open holds


def _open_rows(D: Any, workspace_name: str, observer: str, observed: str) -> list[Any]:
    from src import models  # noqa: PLC0415

    return [
        D.tenant_id == models.scoped_tenant_id(),
        D.workspace_name == workspace_name,
        D.observer == observer,
        D.observed == observed,
        D.deleted_at.is_(None),
        D.internal_metadata["verify"].astext.in_(OPEN),
    ]


async def verify_due(workspace_name: str, observer: str, observed: str) -> bool:
    """Grouped mode: True once the collection holds DERIVER_VERIFY_GROUP_MIN facts waiting
    for the check, or its oldest waiting fact is DERIVER_VERIFY_GROUP_MAX_AGE_SECONDS old."""
    import datetime as dt  # noqa: PLC0415

    from sqlalchemy import func, select  # noqa: PLC0415

    from src import models  # noqa: PLC0415
    from src.dependencies import tracked_db  # noqa: PLC0415

    D = models.Document
    async with tracked_db("fact_verify.due", read_only=True) as db:
        n, oldest = (
            await db.execute(
                select(func.count(), func.min(D.created_at)).where(
                    *_open_rows(D, workspace_name, observer, observed),
                    D.internal_metadata["verify"].astext == "pending",
                )
            )
        ).one()
    if not n:
        return False
    if n >= settings.DERIVER.VERIFY_GROUP_MIN:
        return True
    age = dt.datetime.now(dt.UTC) - oldest.replace(tzinfo=oldest.tzinfo or dt.UTC)
    return age.total_seconds() >= settings.DERIVER.VERIFY_GROUP_MAX_AGE_SECONDS


async def _claim(
    workspace_name: str, observer: str, observed: str, limit: int
) -> list[str]:
    """Mark up to ``limit`` waiting facts (oldest first; a stale claim counts as waiting)
    ``checking`` and return their ids. Rows are locked in id order with SKIP LOCKED, so two
    workers never check the same fact."""
    import time  # noqa: PLC0415

    from sqlalchemy import Float, and_, or_, select, update  # noqa: PLC0415

    from src import models  # noqa: PLC0415
    from src.dependencies import tracked_db  # noqa: PLC0415

    D = models.Document
    now = time.time()
    state = D.internal_metadata["verify"].astext
    claimed_at = D.internal_metadata["verify_claimed_at"].astext.cast(Float)
    pick = (
        select(D.id)
        .where(
            *_open_rows(D, workspace_name, observer, observed),
            or_(
                state == "pending",
                and_(state == "checking", claimed_at < now - CLAIM_TIMEOUT_SECONDS),
            ),
        )
        .order_by(D.created_at, D.id)
        .limit(limit)
    )
    lock = (
        select(D.id)
        .where(D.tenant_id == models.scoped_tenant_id(), D.id.in_(pick))
        .order_by(D.id)
        .with_for_update(skip_locked=True)
    )
    async with tracked_db("fact_verify.claim") as db:
        ids = (
            (
                await db.execute(
                    update(D)
                    .where(D.tenant_id == models.scoped_tenant_id(), D.id.in_(lock))
                    .values(
                        internal_metadata=D.internal_metadata.op("||")(
                            {"verify": "checking", "verify_claimed_at": now}
                        )
                    )
                    .returning(D.id)
                    .execution_options(synchronize_session=False)
                )
            )
            .scalars()
            .all()
        )
        await db.commit()
    return list(ids)


async def _set_state(workspace_name: str, ids: Sequence[str], state: str) -> None:
    from sqlalchemy import update  # noqa: PLC0415

    from src import models  # noqa: PLC0415
    from src.dependencies import tracked_db  # noqa: PLC0415

    if not ids:
        return
    D = models.Document
    async with tracked_db("fact_verify.state") as db:
        await db.execute(
            update(D)
            .where(
                D.tenant_id == models.scoped_tenant_id(),
                D.workspace_name == workspace_name,
                D.id.in_(sorted(ids)),
                D.deleted_at.is_(None),
            )
            .values(
                internal_metadata=D.internal_metadata.op("||")({"verify": state}).op(
                    "-"
                )("verify_claimed_at")
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()


async def verify_pending(
    workspace_name: str, observer: str, observed: str
) -> PassStats | None:
    """Check facts waiting for the check (grouped mode, or a failed call), oldest first, at
    most ``DERIVER_VERIFY_PENDING_BATCH`` in one call per level: the facts are claimed first
    (``checking``), each shown with the ``DERIVER_VERIFY_CONTEXT_MESSAGES`` messages before
    every message it cites. Keep marks a fact kept, drop soft-deletes it, repair stores the
    repaired fact and soft-deletes the old one. A failed call puts them back to pending.
    Returns None when nothing was waiting."""
    from src import crud, schemas  # noqa: PLC0415
    from src.dependencies import tracked_db  # noqa: PLC0415
    from src.embedding_client import embedding_client  # noqa: PLC0415
    from src.exceptions import ResourceNotFoundException  # noqa: PLC0415

    limit = settings.DERIVER.VERIFY_PENDING_BATCH
    if not limit:
        return None
    ids = await _claim(workspace_name, observer, observed, limit)
    if not ids:
        return None
    async with tracked_db("fact_verify.pending.read", read_only=True) as db:
        docs = await crud.fetch_documents_by_ids(
            db, workspace_name, observer, observed, ids
        )
        explicit = [
            d
            for d in docs
            if d.level == "explicit"
            and (d.internal_metadata or {}).get("fact_kind") != "agreement"
        ]
        agreed = [
            d
            for d in docs
            if d.level == "explicit"
            and (d.internal_metadata or {}).get("fact_kind") == "agreement"
        ]
        dream = [d for d in docs if d.level in ("deductive", "inductive")]
        other = [
            d.id for d in docs if d.level not in ("explicit", "deductive", "inductive")
        ]
        msg_ids = [m for d in [*explicit, *agreed] for m in (d.source_message_ids or [])]
        ex_sources, key_of = await message_sources(
            db,
            workspace_name,
            observed,
            msg_ids,
            before=settings.DERIVER.VERIFY_CONTEXT_MESSAGES,
        )
        ex_notes = [
            Note(
                d.content,
                [key_of[m] for m in (d.source_message_ids or []) if m in key_of],
            )
            for d in explicit
        ]
        ag_notes = [
            Note(
                d.content,
                [key_of[m] for m in (d.source_message_ids or []) if m in key_of],
            )
            for d in agreed
        ]
        dr_notes, dr_sources = await dream_inputs(
            db,
            workspace_name,
            observer,
            observed,
            [d.content for d in dream],
            [d.source_ids or [] for d in dream],
        )
        snap = [
            (
                d.id,
                d.level,
                d.content,
                d.session_name,
                dict(d.internal_metadata),
                d.source_message_ids,
                d.source_ids,
            )
            for d in [*explicit, *agreed, *dream]
        ]
    await _set_state(workspace_name, other, "kept")  # no rule for other levels
    outcomes: list[Outcome] = []
    stats = PassStats(facts=len(snap))
    failed = False
    for notes, sources, mode in (
        (ex_notes, ex_sources, "explicit"),
        (ag_notes, ex_sources, "agreement"),
        (dr_notes, dr_sources, "dream"),
    ):
        if not notes:
            continue
        r = await verify_notes(
            observed,
            notes,
            sources,
            mode=mode,  # pyright: ignore[reportArgumentType]
            workspace_name=workspace_name,
            observer=observer,
        )
        stats.input_tokens += r.input_tokens
        stats.output_tokens += r.output_tokens
        failed = failed or r.failed
        if r.failed:  # back to pending
            outcomes.extend(Outcome("keep", n.text, "__pending__") for n in notes)
        else:
            outcomes.extend(r.outcomes)
    back: list[str] = []
    kept: list[str] = []
    for (doc_id, level, content, session, meta, msg_src, doc_src), out in zip(
        snap, outcomes, strict=True
    ):
        if out.kind == "__pending__":
            stats.pending += 1
            back.append(doc_id)
            continue
        if out.kind:
            stats.kinds[out.kind] = stats.kinds.get(out.kind, 0) + 1
        if out.action == "keep":
            stats.kept += 1
            kept.append(doc_id)
            continue
        if out.action == "repair":
            stats.repaired += 1
            embedding = await embedding_client.embed(out.text)
            meta.update(verify="repaired", verify_kind=out.kind, verified_from=content)
            meta.pop("source_ids", None)
            async with tracked_db("fact_verify.pending.repair") as db:
                res = await crud.create_documents(
                    db,
                    [
                        schemas.DocumentCreate(
                            content=out.text,
                            session_name=session,
                            level=level,  # pyright: ignore[reportArgumentType]
                            metadata=schemas.DocumentMetadata(
                                **{
                                    k: v
                                    for k, v in meta.items()
                                    if k in schemas.DocumentMetadata.model_fields
                                }
                            ),
                            embedding=embedding,
                            source_message_ids=msg_src if level == "explicit" else None,
                            source_ids=doc_src if level != "explicit" else None,
                        )
                    ],
                    workspace_name,
                    observer=observer,
                    observed=observed,
                    deduplicate=settings.DERIVER.DEDUPLICATE,
                )
                await db.commit()
                await res.post_commit()
        else:
            stats.dropped += 1
        try:
            async with tracked_db("fact_verify.pending.delete") as db:
                await crud.delete_document_by_id(db, workspace_name, doc_id)
        except ResourceNotFoundException:
            logger.info("fact verify: pending fact %s was already deleted", doc_id)
    await _set_state(workspace_name, kept, "kept")
    await _set_state(workspace_name, back, "pending")
    if failed:
        logger.warning(
            "fact verify pending pass: call failed, %d facts stay pending",
            stats.pending,
        )
    return stats


VERIFY_SWEEP_LIMIT = 20


async def sweep_verify() -> int:
    """For the deriver's periodic sweep: run ``verify_pending`` for collections whose oldest
    waiting fact is DERIVER_VERIFY_GROUP_MAX_AGE_SECONDS old (a member who stopped chatting
    before the group filled, or a failed call). Each under its own tenant. Uses the partial
    index ix_documents_verify_open. Returns how many collections it ran."""
    from sqlalchemy import text  # noqa: PLC0415

    from src.db import tenant_context  # noqa: PLC0415
    from src.dependencies import service_db  # noqa: PLC0415

    if not settings.DERIVER.VERIFY_ENABLED:
        return 0
    async with service_db("fact_verify.sweep", read_only=True) as db:
        rows = (
            await db.execute(
                text(
                    "SELECT tenant_id, workspace_name, observer, observed FROM documents "
                    + "WHERE deleted_at IS NULL "
                    + "AND (internal_metadata ->> 'verify') IN ('pending', 'checking') "
                    + "AND created_at < now() - make_interval(secs => :age) "
                    + "GROUP BY tenant_id, workspace_name, observer, observed "
                    + "ORDER BY min(created_at) LIMIT :n"
                ),
                {
                    "age": settings.DERIVER.VERIFY_GROUP_MAX_AGE_SECONDS,
                    "n": VERIFY_SWEEP_LIMIT,
                },
            )
        ).all()
    ran = 0
    for tenant, ws, observer, observed in rows:
        token = tenant_context.set(tenant)
        try:
            if await verify_pending(ws, observer, observed) is not None:
                ran += 1
        except Exception:  # one collection's error must not end the pass
            logger.exception(
                "fact verify sweep failed for %s/%s/%s", ws, observer, observed
            )
        finally:
            tenant_context.reset(token)
    return ran
