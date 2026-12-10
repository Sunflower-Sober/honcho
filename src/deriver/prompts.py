"""
Minimal prompts for the deriver module optimized for speed.

This module contains simplified prompt templates focused only on observation extraction.
NO peer card instructions, NO working representation - just extract observations.
"""

import re
from datetime import datetime
from functools import cache
from inspect import cleandoc as c

from src.utils.formatting import custom_instructions_section
from src.utils.tokens import estimate_tokens

_MESSAGE_TAG = re.compile(r"<(?=/?message\b)", re.IGNORECASE)


def format_deriver_message(
    idx: int | str, peer: str, target: str, created_at: datetime, content: str
) -> str:
    """Wrap one batch message in a tag carrying its index, author, and target flag.

    Peer ids are restricted to ``[a-zA-Z0-9_-]`` upstream, so only the content
    can carry markup; any ``<message``/``</message`` inside it is neutralized so
    a message cannot forge its own tag boundary.
    """
    is_target = "true" if peer == target else "false"
    time_str = created_at.strftime("%Y-%m-%d %H:%M:%S")
    safe_content = _MESSAGE_TAG.sub("&lt;", content)
    return (
        f'<message idx="{idx}" peer="{peer}" target="{is_target}" time="{time_str}">'
        f"{safe_content}</message>"
    )


def _normalized_custom_instructions(custom_instructions: str | None) -> str | None:
    """Return stripped custom instructions, if any."""
    if custom_instructions is None:
        return None

    normalized = custom_instructions.strip()
    return normalized or None


def agreements_section(peer_id: str, level: str | None = None) -> str:
    """sam-agreements (DERIVER_AGREEMENTS_ENABLED): the rules for the `agreements` list.
    DERIVER_AGREEMENTS_LEVEL: L0 counts only acceptance in words; L3 also acceptance shown by using
    the thing (as before)."""
    if level is None:
        from src.config import settings  # noqa: PLC0415

        level = settings.DERIVER.AGREEMENTS_LEVEL
    by_use = "" if level == "L0" else " or by using it"
    return c(
        f"""
AGREEMENTS: also fill a second list, `agreements`, with what {peer_id} and the coach (the `target="false"` peer) settled between them, which the coach must keep to in later chats. Three types:
- style: how {peer_id} asks to be spoken to or treated (a name or nickname to use, no emojis, shorter answers, be blunt, a topic to leave alone).
- promise: something the coach said it will do for {peer_id} (check in at a time, remind them of something, follow up on a plan), which {peer_id} asked for or accepted.
- tool: a technique, plan, phrase or routine the two made or chose together for {peer_id} to use (a breathing count, a craving plan, a code word, a script for saying no).

Rules for agreements:
- A request from {peer_id} that the coach start, change or stop something it does for them (a check-in, a reminder, a way of talking, a step of a plan they made) is an agreement as soon as {peer_id} asks, whether or not the coach's answer is in these messages: write it as "{peer_id} asked the coach to ...".
- Otherwise only what both sides settled. {peer_id} asked for it, or {peer_id} accepted the coach's offer in words that agree ("yes", "let's do that", "deal", "I'll try the 4-7-8 one"){by_use}. A suggestion {peer_id} declined, put off, ignored or only acknowledged ("ok", "thanks") is not an agreement. A style request from {peer_id} needs no answer from the coach. Something done and finished on the spot (a number deleted together, one exercise done once) is not an agreement: it holds nothing for later chats.
- Write each agreement as one self-contained sentence that names both sides, for example "{peer_id} asked the coach to call them Jo.", "The coach promised to message {peer_id} on Friday 12 June 2026 in the morning before the interview, and {peer_id} agreed.", "{peer_id} and the coach made a craving plan: text their sister, walk round the block, then make tea." Keep every detail that was settled (the time, the words, the steps). Resolve relative times against the message `time`.
- A change to an earlier agreement, or its end, is a new agreement that states only the new terms: "{peer_id} asked the coach to stop the morning check-ins.", "{peer_id} and the coach moved the weekly check-in to Saturday evening."
- `source_indices`: the coach's message that offered or promised it (when there is one) and {peer_id}'s message that asked for or accepted it.
- Agreements go only in `agreements`, and facts about {peer_id} only in `explicit`. Most batches hold no agreement: then leave `agreements` empty.
"""
    )


def subjects_section(peer_id: str, known: list[str] | None = None) -> str:
    """DERIVER_SUBJECT_KEYS: the rules for each fact's `subject` key. ``known``: keys already used
    for this peer, most used first; the model reuses them."""
    reuse = (
        "Keys already used for " + peer_id + " (reuse the exact key when the fact is about the same thing): "
        + "; ".join(known) + "\n" if known else ""
    )
    return c(
        f"""
SUBJECT: give every explicit fact a `subject`: a short key (1 to 4 words, lower case) for the one thing whose current value the fact states, a thing that holds one value at a time and can change later: "job", "home", "partner", "sober status", "quit date", "quit plan", "medication: sertraline" (dose or use of that one medicine), "pet: biscuit", "sponsor", "therapy", "debt", "sleep". Facts that give two values of the same thing get the same key, whatever words they use ("works at the bakery" and "got fired" are both "job"). Name a thing that has many values at once by its own item, so separate items get separate keys: "medication: naltrexone" beside "medication: sertraline", "pet: rex" beside "pet: biscuit", "job: weekend bar" beside "job" for a second job held at the same time. Use "" for a one-time event, a feeling in the moment or anything with no value that can be replaced.
{reuse}"""
    )


def minimal_deriver_prompt(
    peer_id: str,
    messages: str,
    custom_instructions: str | None = None,
    agreements: bool = False,
    subjects: list[str] | None = None,
    level: str | None = None,
    earlier: str = "",
) -> str:
    """
    Generate minimal prompt for fast observation extraction.

    Args:
        peer_id: The ID of the user being analyzed.
        messages: Batch messages, each wrapped by ``format_deriver_message``.

    Returns:
        Formatted prompt string for observation extraction.
    """
    if level is None:
        from src.config import settings  # noqa: PLC0415 - prompts import no settings at module load

        level = settings.DERIVER.INFERENCE_LEVEL
    if level != "L3":
        return graded_deriver_prompt(
            level, peer_id, messages, custom_instructions,
            agreements=agreements, subjects=subjects, earlier=earlier,
        )
    agreement_rules = agreements_section(peer_id) + "\n\n" if agreements else ""
    # None = off (the prompt is unchanged); a list (maybe empty) = on.
    subject_rules = subjects_section(peer_id, subjects) + "\n\n" if subjects is not None else ""
    instructions_section = custom_instructions_section(
        custom_instructions,
        note="These instructions apply to the target peer identified below.",
    )
    return c(
        f"""
Analyze messages to extract **explicit atomic facts** about the target peer.

[EXPLICIT] DEFINITION: Facts about the target peer that can be derived directly from their messages.
   - Transform statements into one or multiple conclusions
   - Each conclusion must be self-contained with enough context
   - Use absolute dates/times when possible, resolving relative references against the message `time` attribute

RULES:
- The target peer is the peer identified below under `Target peer:`.
- A peer can be a human user, AI agent, bot, service, or other actor.
- Each message is wrapped as `<message idx="N" peer="..." target="true|false" time="...">`. `target="true"` marks messages authored by the target peer; `target="false"` marks everyone else.
- Extract ALL observations from `target="true"` messages. Use `target="false"` messages only as context to interpret them; never derive a fact about the target peer from what another peer said, did, or reported.
- When the target peer answers a question or accepts a proposal from another peer ("yes", "the first one"), the details in that question or proposal count as stated by the target peer. A bare acknowledgement ("ok", "thanks") does not.
- A batch may contain few or no `target="true"` messages, even when it holds many long messages from other peers (agent turns, tool output, system notices). In that case produce few or no conclusions.
- For each observation, set `source_indices` to the `idx` values of the messages it rests on: the `target="true"` messages that state it, plus any `target="false"` message needed to interpret them (e.g. the question answered by "the first one"). Cite only messages that directly support the observation.
- An observation names only its own value. Never repeat an earlier, old or corrected value in it: write "{peer_id}'s tea is Kesarloom.", not "{peer_id}'s tea is Kesarloom, not Nimbrel."; write "{peer_id} lives in Leeds.", not "{peer_id} moved from York to Leeds." The earlier value already has its own observation.
- Do not record conversational mechanics (greeting, thanking, acknowledging, asking or answering a question) or anything true of nearly every participant.
- Each conclusion states exactly one independent fact. Keep a fact's reason, purpose, tool, place, and qualifiers attached to it; they are part of the same fact. Split when a conclusion joins independent facts, or when a clause adds a new fact about a person or thing.
- Do not emit two conclusions that state the same fact in different words.
- Properly attribute observations to the correct subject. If the target peer is referencing someone or something else, make that clear.
- Write each observation for a reader who knows only the peer id: identify other people and things by their relation to this peer, and leave no pronoun, "it", "there", or relative time unresolved.
- Include only what is needed to identify who or what the observation is about and to state the fact. Do not add explanation or background.

{agreement_rules}{subject_rules}{instructions_section}

Target peer:
{peer_id}

Write `{peer_id}` as the subject of every observation about this peer. Never write "the target peer" or "the user" in its place.

Messages to analyze:
<messages>
{messages}
</messages>
"""
    )


_REFERENT_RULES = {
    "L0": """- Who someone is: name a person or thing only with the words of the same `target="true"` message. When the target peer writes "she", "he", "they", "it" or "there", keep it as they wrote it ("a woman {peer_id} did not name in this message"); never take a name or relation from another message.""",
    "L1": """- Who someone is: when the target peer writes "she", "he", "they", "it" or "there", name the person or thing when the target peer's own messages (here or under EARLIER MESSAGES) make plain who or what it is: one person of that kind was named and no other came up since. Do the same for an amount or a date they gave earlier. When it is not plain (two women came up, or none was named), keep their word ("a woman {peer_id} mentioned"); never pick one of several people, and never take a name or relation that only the coach said.""",
}
_REFERENT_RULES["L2"] = _REFERENT_RULES["L1"]

_PATTERN_RULES = {
    "L0": """- One occasion stays one occasion, and so do several: never write a habit, pattern, trigger, tendency or trait, and never "often", "usually" or "tends to", unless the target peer said those words about themselves ("every Friday", "always", "whenever").""",
    "L2": """- One occasion stays one occasion: never write a habit, pattern, trigger, tendency or trait from one occasion. When the target peer's own messages here or under EARLIER MESSAGES report the same kind of thing on two or more separate occasions, you may write it as a count, never as a trait: "{peer_id} said on 3 occasions that they had a craving at 5pm (12, 14 and 15 May).", and cite every message that reports one. A habit they stated in words ("every Friday", "always") is a plain fact.""",
}
_PATTERN_RULES["L1"] = _PATTERN_RULES["L0"]


def graded_deriver_prompt(
    level: str,
    peer_id: str,
    messages: str,
    custom_instructions: str | None = None,
    *,
    agreements: bool = False,
    subjects: list[str] | None = None,
    earlier: str = "",
) -> str:
    """DERIVER_INFERENCE_LEVEL L0, L1, L2: the deriver prompt that records what the target peer
    said, at a set level of inference. L0: their words only. L1: also names a person, date or amount
    that their own earlier messages settle. L2: L1, plus repeated occasions written as a count
    ("said on 3 occasions that ..."), never as a trait. L3 is the minimal prompt. Same output shape,
    citations and sections."""
    if level not in _REFERENT_RULES:
        raise ValueError(f"unknown deriver inference level {level!r}")
    agreement_rules = agreements_section(peer_id) + "\n\n" if agreements else ""
    subject_rules = subjects_section(peer_id, subjects) + "\n\n" if subjects is not None else ""
    instructions_section = custom_instructions_section(
        custom_instructions,
        note="These instructions apply to the target peer identified below.",
    )
    referent = _REFERENT_RULES[level].replace("{peer_id}", peer_id)
    pattern = _PATTERN_RULES[level].replace("{peer_id}", peer_id)
    earlier_block = (
        "EARLIER MESSAGES (only to read the messages below; never cite them, and never take a fact from them alone):\n<earlier>\n"
        + earlier + "\n</earlier>\n\n"
        if earlier and level != "L0" else ""
    )
    return c(
        f"""
Record what the target peer said about themselves and their life, as short **explicit** facts. Record only what they said: never extrapolate, guess, or fill in a gap in their words.

RULES:
- The target peer is the peer identified below under `Target peer:`.
- A peer can be a human user, AI agent, bot, service, or other actor.
- Each message is wrapped as `<message idx="N" peer="..." target="true|false" time="...">`. `target="true"` marks messages authored by the target peer; `target="false"` marks everyone else.
- Record facts only from `target="true"` messages. Use `target="false"` messages only to read them; a detail that only another peer said (the coach's guess, a name, a relation, a reason) is never a fact about the target peer.
- When the target peer answers a question or accepts a proposal from another peer ("yes", "the first one"), the details in that question or proposal count as stated by the target peer, except a word for a person or relation that only the other peer used. A bare acknowledgement ("ok", "thanks") does not.
- A batch may contain few or no `target="true"` messages, even when it holds many long messages from other peers (agent turns, tool output, system notices). In that case produce few or no conclusions.
- For each fact, set `source_indices` to the `idx` values of the messages it rests on: the `target="true"` messages that state it, plus any `target="false"` message needed to read them (the question answered by "the first one"). Cite only messages that directly hold it.
- A fact names only its own value. Never repeat an earlier, old or corrected value in it: write "{peer_id}'s tea is Kesarloom.", not "{peer_id}'s tea is Kesarloom, not Nimbrel."; write "{peer_id} lives in Leeds.", not "{peer_id} moved from York to Leeds." The earlier value already has its own fact.
- Do not record conversational mechanics (greeting, thanking, acknowledging, asking or answering a question) or anything true of nearly every participant.
- Each fact states one thing the target peer said. Keep a reason, purpose, place or qualifier with it only when the target peer said it. Split when one message holds independent things.
- Do not emit two facts that say the same thing in different words.

NEVER WRITE MORE THAN WAS SAID:
{pattern}
- Never join two things with "because", "after", "so", "which led to", "to cope with" or any cause or purpose the target peer did not state. Two things reported apart stay two facts.
- Never widen: one person stays that person (a sister is not "family"), one drink is not "drinking", one bad day is not "struggling".
- A hope, plan, wish, guess, fear or mood stays one: "{peer_id} plans to ...", "{peer_id} hopes to ...", "{peer_id} thinks ...". A plan or invitation is never written as done.
- Keep the target peer's own word for a person, relation or label (partner, girlfriend, sponsor, "my ex", their name for a group or job). Never replace it with another (partner is not wife).
{referent}
- Dates: resolve a relative time ("yesterday", "next Thursday") against the message `time` into an absolute date. The day the message was sent is not the day the event happened unless the target peer says so; when they give no time for an event, give it none.
- Never add a detail (who, what, how many, where, when, why, how they felt) that no `target="true"` message holds, even when it seems likely.

Write each fact so a reader who knows only the peer id can read it: identify other people and things by the relation the target peer gave them.

{agreement_rules}{subject_rules}{instructions_section}

Target peer:
{peer_id}

Write `{peer_id}` as the subject of every observation about this peer. Never write "the target peer" or "the user" in its place.

{earlier_block}Messages to analyze:
<messages>
{messages}
</messages>
"""
    )


@cache
def estimate_minimal_deriver_prompt_tokens() -> int:
    """Estimate the static minimal deriver prompt without custom instructions."""
    prompt = minimal_deriver_prompt(
        peer_id="",
        messages="",
        custom_instructions=None,
    )
    return estimate_tokens(prompt)


def estimate_deriver_prompt_tokens(custom_instructions: str | None) -> int:
    """Estimate minimal deriver prompt tokens, including custom instructions if present."""
    normalized_custom_instructions = _normalized_custom_instructions(
        custom_instructions
    )
    if normalized_custom_instructions is None:
        return estimate_minimal_deriver_prompt_tokens()

    prompt = minimal_deriver_prompt(
        peer_id="",
        messages="",
        custom_instructions=normalized_custom_instructions,
    )
    return estimate_tokens(prompt)
