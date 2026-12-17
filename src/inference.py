"""Сравнения только внутри режимов отбора, фон локален."""

from itertools import groupby

import numpy as np
import pandas as pd

from src.common import CFG
from src.corpus import write
from src.hypothesis_testing import near_mask
from src.retrieval import PHRASES, ROUTES, lexical

OUTCOMES = {
    "выбор": {"выбор"},
    "ответственность": {"ответственность"},
    "страх или тревога": {"страх", "тревога"},
    "напряжение": set(CFG["groups"]["tension"]),
}


def holm(p):
    p = np.asarray(p)
    order = p.argsort()
    q = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(1, q[np.argsort(order)])


def summarize(corpus, meta, frame):
    rows = []
    for k, sents in corpus.items():
        words = [w for _, _, ws in sents for w in ws]
        target = frame[frame.id == k]
        counts = {
            w: words.count(w) for w in CFG["concepts"] + ["свободный", "свободно"]
        }
        counts["семейство"] = sum(map(lexical, words))
        for phrase in PHRASES:
            seq = phrase.split()
            counts[phrase] = sum(
                words[i : i + len(seq)] == seq
                for i, w in enumerate(words)
                if w == seq[0]
            )
        for term, n in counts.items():
            rows.append(
                {
                    "id": k,
                    "author": meta.loc[k, "author"],
                    "tier": meta.loc[k, "tier"],
                    "term": term,
                    "n": n,
                    "words": len(words),
                    "rate": 1e4 * n / len(words),
                }
            )
        assert len(words) == meta.loc[k, "words"] and target.end.max() == len(words)
    freq = pd.DataFrame(rows)
    write("frequencies", freq)
    values = []
    for (tier, term), part in freq.groupby(["tier", "term"]):
        values.append(
            {
                "tier": tier,
                "term": term,
                "pooled": part.n.sum() * 1e4 / part.words.sum(),
                "works": part.rate.mean(),
                "authors": part.groupby("author").rate.mean().mean(),
            }
        )
    write("balance", values)
    write("routes", pd.crosstab(frame.id, frame.route).reindex(columns=ROUTES), True)


def segments(sents):
    for _, group in groupby(sents, key=lambda r: r[0]):
        words = [w for h, s, ws in group for w in ws]
        for start in range(0, len(words), 2000):
            yield words[start : start + 2000]


def simulate(sents, r, kind, rng, reps=4999):
    # Одна и та же перестановка для всех четырёх исходов в сегменте.
    n = 0
    hits = np.zeros((4, reps + 1))
    for words in segments(sents):
        centers = np.flatnonzero(
            [
                w == "свобода"
                if kind == "noun"
                else lexical(w)
                or (kind == "family" and words[i : i + 2] == ["право", "выбор"])
                for i, w in enumerate(words)
            ]
        )
        if not len(centers):
            continue
        n += len(centers)
        offsets = np.r_[0, rng.integers(len(words), size=reps)]
        idx = (centers[None, :] + offsets[:, None]) % len(words)
        for j, targets in enumerate(OUTCOMES.values()):
            hits[j] += near_mask(words, targets, r)[idx].sum(axis=1)
    return n, hits


def local_tests(corpus, meta):
    core = meta[meta.tier == "основа"]
    main = []
    checks = []
    works = []
    for kind in ["family", "noun", "without_right"]:
        for r in [10, 5, 20]:
            estimates = {}
            for i, k in enumerate(core.index):
                n, hits = simulate(corpus[k], r, kind, np.random.default_rng(42 + i))
                if n:
                    estimates[k] = hits * 100 / n
                    for j, o in enumerate(OUTCOMES):
                        works.append(
                            {
                                "id": k,
                                "mode": kind,
                                "r": r,
                                "outcome": o,
                                "anchors": n,
                                "hits": int(hits[j, 0]),
                                "expected": hits[j, 1:].mean(),
                            }
                        )
            drop = (
                [("все", "")]
                + [("текст", k) for k in core.index]
                + [("автор", a) for a in core.author.unique()]
            )
            for level, key in drop:
                chosen = [k for k in estimates if k != key and core.author[k] != key]
                authors = core.loc[chosen, "author"]
                by_author = [
                    np.mean([estimates[k] for k in g.index], axis=0)
                    for _, g in authors.groupby(authors)
                ]
                test = np.mean(by_author, axis=0)
                for j, outcome in enumerate(OUTCOMES):
                    obs = test[j, 0]
                    null = test[j, 1:]
                    row = {
                        "mode": kind,
                        "r": r,
                        "excluded": level,
                        "name": key,
                        "authors": len(by_author),
                        "works": len(chosen),
                        "outcome": outcome,
                        "observed": obs,
                        "expected": null.mean(),
                        "effect_pp": obs - null.mean(),
                    }
                    checks.append(row)
                    if not key and kind == "family" and r == 10:
                        main.append(
                            dict(
                                **row,
                                p=(1 + (null >= obs - 1e-12).sum()) / len(test[j]),
                            )
                        )
    results = pd.DataFrame(main)
    results["holm"] = holm(results.p)
    write("local_tests", results)
    write("sensitivity", checks)
    write("local_by_work", works)
