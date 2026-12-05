"""Score the supersede judge on labelled cases; prints counts only.

    python scripts/supersede_judge_eval.py [--rev REV] [--reps N] [--no-source] [--runs LOG --labels JSON]

Cases: tests_sam/supersede_cases.py (synthetic). With --runs, the judge inputs a running stack wrote
to TEMPORAL_DEBUG_LOG ("run" lines) are replayed instead, and --labels gives the pairs that must
close ({"must": [[new_id, old_id], ...], "must_not": [...]}); unlabelled pairs are counted apart.
--rev scores the prompt of that git revision (its supersede_prompt, without the peer's words)
instead of this tree's. Calls the deriver's model through honcho_llm_call; run from the repository
root with config.toml (sam/config.toml) and LLM_OPENAI_API_KEY set. --pg names a Postgres (any, e.g.
a test DB) for the english text search lexemes the step uses (word_lexemes); the texts are sent to
it and nothing is stored.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import subprocess
import sys
from collections import Counter
from typing import Any
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings  # noqa: E402
from src.crud import temporal_facts as tf  # noqa: E402
from src.llm import honcho_llm_call  # noqa: E402
from src.utils import keyword as kw  # noqa: E402


def prompt_of(rev: str | None):
    if rev is None:
        return tf.supersede_prompt
    src = subprocess.run(["git", "show", f"{rev}:src/crud/temporal_facts.py"], capture_output=True, text=True,
                         check=True, cwd=Path(__file__).resolve().parents[1]).stdout
    body = src[src.index("def supersede_prompt("):src.index("\ndef _said_at(")]
    ns = dict(vars(tf))
    exec(body, ns)  # noqa: S102 - our own file at a known revision
    return ns["supersede_prompt"]


def when(s: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(s)
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


def from_cases(no_source: bool, merge: bool = False):
    """Groups of (name, peer, new, old, must, must_not, reasons). A case's close entry may name the
    reason the judge must give ((n, o, "corrected")); "allow" pairs are neither must nor must-not;
    "not_corrected" pairs may close but never as corrected (reasons[pair] = "not corrected")."""
    from tests_sam.supersede_cases import CASES, P
    groups = []
    for k, c in enumerate(CASES):
        # An entry may end with the date its fact starts (valid_from), else the day it was said.
        new = [tf.Pending(f"c{k}n{i + 1}", e[1], when(e[0]), when(e[3] if len(e) > 3 else e[0]), None,
                          source=None if no_source else e[2])
               for i, e in enumerate(c["new"])]
        old = [tf.Old(f"c{k}o{i + 1}", e[1], when(e[0]), when(e[2] if len(e) > 2 else e[0]))
               for i, e in enumerate(c["old"])]
        pid = lambda a, b: (f"c{k}n{a}", f"c{k}o{b}")
        must = {pid(*e[:2]) for e in c["close"]}
        reasons = {pid(*e[:2]): e[2] for e in c["close"] if len(e) > 2}
        reasons.update({pid(a, b): "not corrected" for a, b in c.get("not_corrected", [])})
        allow = {pid(a, b) for a, b in c.get("allow", [])} | {pid(a, b) for a, b in c.get("not_corrected", [])}
        groups.append((c["name"], P, new, old, must, {(n.id, o.id) for n in new for o in old} - must - allow, reasons))
    if merge:  # one call over every case, as a backlog run judges many facts at once
        new = sorted((n for g in groups for n in g[2]), key=lambda n: (n.said_at, n.id))
        old = sorted((o for g in groups for o in g[3]), key=lambda o: (o.said_at, o.id))
        must = {m for g in groups for m in g[4]}
        must_not = {m for g in groups for m in g[5]}  # pairs across cases are unlabelled
        reasons = {k: v for g in groups for k, v in g[6].items()}
        groups = [("all cases", P, new, old, must, must_not, reasons)]
    yield from groups


LEX: dict[str, str] = {}  # word -> lexeme for every word of the inputs (tf.word_lexemes), set in main


def strings_in(x: Any):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings_in(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from strings_in(v)


def source_of(content: str, messages: list[str], olds: list[str]) -> str | None:
    """As _load_sources: the newest messages first in the export, shown oldest first."""
    if not messages:
        return None
    new_words = kw.query_words(content)
    old_words = tf.old_value_words(content, olds, LEX)
    return " … ".join(tf.source_excerpt(m, new_words, old_words) for m in reversed(messages))


def from_runs(log: str, labels: str, no_source: bool, unlabelled: bool = False):
    lab = json.load(open(labels))
    must_all = {tuple(x) for x in lab["must"]}
    must_not_all = {tuple(x) for x in lab.get("must_not", [])}
    for k, line in enumerate(open(log)):
        r = json.loads(line)
        if r.get("event") != "run":
            continue
        text_of = {o["id"]: o["content"] for o in r["old"]}
        new = [tf.Pending(n["id"], n["content"], when(n["said"]), when(n["said"]), None,
                          source=None if no_source else source_of(
                              n["content"], n.get("messages", []),
                              [text_of[c] for c in r.get("per_new", {}).get(n["id"], []) if c in text_of]))
               for n in r["new"]]
        old = [tf.Old(o["id"], o["content"], when(o["said"]), when(o["said"])) for o in r["old"]]
        pairs = {(n.id, o.id) for n in new for o in old}
        must, must_not = pairs & must_all, pairs & must_not_all
        if bool(must or must_not) != unlabelled:
            yield f"run{k}", r["observed"], new, old, must, must_not, {}


async def judge(prompt_fn, peer, new, old) -> set[tuple[str, str]]:
    try:
        prompt = prompt_fn(peer, new, old, settings.TEMPORAL.KEEP_EVENTS)
    except TypeError:  # --rev of a prompt without the keep_events argument
        prompt = prompt_fn(peer, new, old)
    r = await honcho_llm_call(model_config=settings.DERIVER.MODEL_CONFIG, prompt=prompt,
                              max_tokens=tf.SUPERSEDE_MAX_TOKENS, response_model=tf.SupersedeOutput,
                              json_mode=True, enable_retry=True, trace_name="supersede_eval")
    out: dict[tuple[str, str], str] = {}  # pair -> the reason the judge gave
    for ch in r.content.closes:
        if 1 <= ch.new <= len(new):
            for o in ch.old:
                if 1 <= o <= len(old) and new[ch.new - 1].id != old[o - 1].id:
                    out[(new[ch.new - 1].id, old[o - 1].id)] = getattr(ch, "reason", "changed")
    return out, r.input_tokens, r.output_tokens


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-source", action="store_true")
    ap.add_argument("--runs")
    ap.add_argument("--labels")
    ap.add_argument("--merge", action="store_true", help="all synthetic cases in one call")
    ap.add_argument("--verbose", action="store_true", help="per-case counts (synthetic cases only)")
    ap.add_argument("--k", type=int, default=0,
                    help="add each NEW fact's k nearest (cosine <= VECTOR_MAX_DISTANCE) from the peer's facts said "
                         "before it, across the whole set, to the judged OLD facts (VECTOR_CANDIDATES A/B)")
    ap.add_argument("--pg", required=True, help="postgresql+psycopg URI for the text search lexemes")
    a = ap.parse_args()
    # Settings read ./config.toml, so the eval runs from a directory holding a copy of it, and
    # refuses anything else.
    sam_cfg = Path(__file__).resolve().parents[1] / "sam" / "config.toml"
    here = Path.cwd() / "config.toml"
    if not here.exists() or here.read_bytes() != sam_cfg.read_bytes():
        sys.exit(f"run from a directory whose config.toml is a copy of {sam_cfg} (the image's config)")
    mc = settings.DERIVER.MODEL_CONFIG
    judge_model = f"{mc.model} (thinking_effort {mc.thinking_effort}, max_tokens {tf.SUPERSEDE_MAX_TOKENS})"
    print(f"judge model: {judge_model}, keep_events {settings.TEMPORAL.KEEP_EVENTS}")
    fn = prompt_of(a.rev)
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    if a.runs:
        texts = list(strings_in([json.loads(line) for line in open(a.runs)]))
    else:
        from tests_sam.supersede_cases import CASES
        texts = list(strings_in(CASES))
    engine = create_async_engine(a.pg)
    async with AsyncSession(engine) as s:
        LEX.update(await tf.word_lexemes(s, (w for t in texts for w in tf.words_of(t))))
    await engine.dispose()
    groups = list(from_runs(a.runs, a.labels, a.no_source) if a.runs else from_cases(a.no_source, a.merge))
    tot = Counter()
    sem = asyncio.Semaphore(8)

    async def one(g):
        async with sem:
            return g, await judge(fn, g[1], g[2], g[3])

    # The final outcome of each close the judge gives, through the step's own decision: the time
    # rule, and a corrected mark only where correction_shape and correction_closes_old allow it.
    # Vectors from the fork's embedding model. Real runs: each row's start date is recomputed as the
    # step does (temporal.anchor on its text at its said time); stored rows hold rewritten text, so
    # this can miss dated old values (an approximation, stated in the output).
    from src.embedding_client import embedding_client
    from src.utils import temporal
    vec: dict[str, Any] = {}
    rows = {x.id: x.content for g in groups for x in [*g[2], *g[3]]}
    ids = sorted(rows)
    for i0 in range(0, len(ids), 500):
        for i, v in enumerate(await embedding_client.simple_batch_embed([rows[x] for x in ids[i0:i0 + 500]])):
            vec[ids[i0 + i]] = v
    new_of = {n.id: n for g in groups for n in g[2]}
    old_of = {o.id: o for g in groups for o in g[3]}
    if a.runs:
        for x in [*new_of.values(), *old_of.values()]:
            start = temporal.anchor(x.content, x.said_at)[1]
            if start:
                x.valid_from = dt.datetime.combine(start, dt.time(), dt.UTC)
    for n in new_of.values():
        n.embedding = vec.get(n.id)
    if a.k:
        # The step's store is not here; the pool is every fact of the peer in this set (OLD rows
        # and NEW rows), said before the NEW fact. Recorded candidates stay; the k nearest join.
        import numpy as np
        unit = {i: np.asarray(v, dtype=np.float32) / np.linalg.norm(v) for i, v in vec.items()}
        pool: dict[str, dict[str, Any]] = {}
        for g in groups:
            for o in g[3]:
                pool.setdefault(g[1], {})[o.id] = o
            for n in g[2]:
                pool.setdefault(g[1], {}).setdefault(n.id, tf.Old(n.id, n.content, n.said_at, n.valid_from))
        added = 0
        for gi, g in enumerate(groups):
            old = list(g[3])
            have = {o.id for o in old} | {n.id for n in g[2]}
            for n in g[2]:
                near = sorted((1.0 - float(unit[n.id] @ unit[o.id]), o.id) for o in pool[g[1]].values()
                              if o.said_at < n.said_at and o.id != n.id)
                for _d, oid in [x for x in near if x[0] <= tf.VECTOR_MAX_DISTANCE][:a.k]:
                    if oid not in have:
                        have.add(oid)
                        o = pool[g[1]][oid]
                        old.append(o)
                        old_of.setdefault(oid, o)
                        added += 1
            old.sort(key=lambda o: (o.said_at, o.id))
            groups[gi] = (g[0], g[1], g[2], old, *g[4:])
        print(f"k={a.k}: OLD facts added beyond the recorded candidates {added}")
    guard = Counter()

    def old_closed(pair: tuple[str, str], reason: str) -> bool:
        n, o = new_of[pair[0]], old_of[pair[1]]
        history = tf._closes_new(n, o)  # pyright: ignore[reportPrivateUsage]
        if history and reason == "corrected":
            guard["touched"] += 1
            if tf.correction_honoured(n, o, vec.get(o.id), LEX):
                guard["honoured"] += 1
                history = False
        return not history

    item_of = json.load(open(a.labels)).get("item_of", {}) if a.labels else {}
    per_item: dict[str, Counter] = {}
    for rep in range(a.reps):
        for (name, _, _, _, must, must_not, reasons), (marks, tin, tout) in await asyncio.gather(*(one(g) for g in groups)):
            got = set(marks)
            for pair in must:
                iid = tuple(item_of.get(f"{pair[0]} {pair[1]}", ["?", "?"]))
                per_item.setdefault(iid, Counter())["closed" if pair in got else "kept"] += 1
            c = Counter(tp=len(got & must), fn=len(must - got), fp=len(got & must_not),
                        other=len(got - must - must_not), tin=tin, tout=tout)
            if vec:
                c["final_old_closed"] += sum(old_closed(p_, marks[p_]) for p_ in must if p_ in marks)
                c["final_wrong_closes"] += sum(old_closed(p_, marks[p_]) for p_ in must_not if p_ in marks)
                c["final_current_closed"] += sum(old_closed(p_, marks[p_]) for p_, w in reasons.items()
                                                 if w == "not corrected" and p_ in marks)
            for pair, want in reasons.items():
                if pair not in marks:
                    continue
                if want == "not corrected":
                    c["corrected_wrong"] += marks[pair] == "corrected"
                else:
                    c["reason_right" if marks[pair] == want else "reason_wrong"] += 1
            tot += c
            if a.verbose and (c["fn"] or c["fp"]):
                print(f"rep {rep} {name}: missed {c['fn']}, wrong closes {c['fp']}")
    pos = tot["tp"] + tot["fn"]
    print(f"model={mc.model} keep_events={settings.TEMPORAL.KEEP_EVENTS} rev={a.rev or 'tree'} source={'off' if a.no_source else 'on'} reps={a.reps} groups={len(groups)}: "
          f"must-close {tot['tp']}/{pos} closed, must-not {tot['fp']} wrongly closed, unlabelled closes {tot['other']}, "
          f"reasons right {tot['reason_right']} wrong {tot['reason_wrong']}, corrected where not {tot['corrected_wrong']}, "
          f"final: must-close old rows closed {tot['final_old_closed']}/{pos}, must-not old rows closed "
          f"{tot['final_wrong_closes']}, current facts closed by a not-a-correction pair {tot['final_current_closed']}, "
          f"guard: corrected history pairs {guard['touched']}, honoured {guard['honoured']}, "
          f"tokens in {tot['tin']} out {tot['tout']}, judge calls {len(groups) * a.reps}")


if __name__ == "__main__":
    asyncio.run(main())
