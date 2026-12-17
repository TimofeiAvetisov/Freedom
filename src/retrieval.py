"""Систематическая рамка. Оценка поиска отделена от разметки."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src.common import PROC
from src.corpus import write as save
from src.embeddings import encode
from src.preprocess import WORD

QUERIES = [
    "Может ли человек выбирать свой путь и принимать решения самостоятельно?",
    "Можно ли отказаться от собственного решения и довериться чужой власти ради спокойствия?",
    "Кто отвечает за поступок и последствия собственного выбора?",
    "Возможность поступить иначе вопреки необходимости и принуждению",
    "Чем грозит человеку независимость и как сохранить право быть собой?",
    "Как распоряжаться своей жизнью и осуществлять свои намерения?",
]
DICTIONARY = {
    "воля",
    "своеволие",
    "своевольный",
    "произвол",
    "автономия",
    "автономный",
    "независимость",
    "независимый",
    "самоопределение",
    "самостоятельность",
    "самостоятельный",
    "самостоятельно",
    "подчинение",
    "подчиниться",
    "подчиняться",
    "повиноваться",
    "выбор",
    "выбирать",
    "выбрать",
    "распоряжаться",
    "принуждение",
    "рабство",
    "послушание",
    "ответственность",
    "ответственный",
    "освобождение",
    "освобождать",
    "освободиться",
}
PHRASES = [
    "свободный воля",
    "свобода выбор",
    "свобода личность",
    "право выбор",
    "возможность выбор",
    "отказ от самостоятельность",
    "ответственность за свой решение",
    "ответственность за собственный решение",
]


def lexical(w):
    return w in {
        "свобода",
        "свободный",
        "свободно",
        "свободен",
        "свободолюбие",
        "свободолюбивый",
        "свободомыслие",
        "свободомыслящий",
    }


def spans(n):
    starts = list(range(0, n, 48))
    if len(starts) > 1 and n - starts[-1] < 24:
        starts.pop()
    return list(zip(starts, starts[1:] + [n]))


def units(k, sentences):
    text = " ".join(s for h, s, w in sentences)
    matches = list(WORD.finditer(text))
    words = [x for h, s, w in sentences for x in w]
    ids = [i for i, (_, s, w) in enumerate(sentences, 1) for _ in w]
    assert len(ids) == len(matches)
    for a, b in spans(len(words)):
        lemmas = words[a:b]
        # Устойчивые сочетания проверяются и при переходе через край блока.
        phrases = [
            p
            for p in PHRASES
            if any(
                words[i : i + len(p.split())] == p.split()
                for i in range(a, b)
                if words[i] == p.split()[0]
            )
        ]
        lex = any(map(lexical, lemmas)) or "право выбор" in phrases
        direct = "свобода" in lemmas
        terms = sorted(set(lemmas) & DICTIONARY)
        yield {
            "uid": f"{k}-{a + 1:06}",
            "id": k,
            "start": a + 1,
            "end": b,
            "first": ids[a],
            "last": ids[b - 1],
            "noun": direct,
            "lex": lex,
            "terms": " ".join(terms),
            "phrases": " | ".join(phrases),
            "text": text[
                0 if not a else matches[a].start() : matches[b].start()
                if b < len(matches)
                else None
            ].strip(),
            "lemmas": lemmas,
        }


def retrieve(k, sentences):
    df = pd.DataFrame(units(k, sentences))
    x, cut = encode("embedding", df.text.tolist())
    queries, _ = encode("embedding", QUERIES)
    scores = normalize(x) @ normalize(queries).T
    df["score"] = scores.max(axis=1)
    df["query"] = scores.argmax(axis=1) + 1
    df["cut"] = cut
    df["route"] = np.select(
        [df.noun, df.lex, df.terms.ne("") | df.phrases.ne("")],
        ["noun", "family", "dictionary"],
        default="background",
    )
    pool = df[df.route == "background"]
    df.loc[pool.nlargest(int(np.ceil(0.04 * len(pool))), "score").index, "route"] = (
        "vector"
    )
    print(k, len(df), int(cut.sum()), flush=True)
    return df


ROUTES = ["noun", "family", "dictionary", "vector", "background"]


def draw(frame, meta):
    rng = np.random.default_rng(271828)
    out = []
    for k in meta.index:
        cap = [4, 2, 3, 3, 4] if meta.loc[k, "tier"] == "основа" else [3, 1, 2, 2, 3]
        for route, m in zip(ROUTES, cap):
            group = frame[(frame.id == k) & (frame.route == route)]
            if group.empty:
                continue
            n = min(m, len(group))
            sample = group.loc[rng.choice(group.index, n, replace=False)].copy()
            sample["population"] = len(group)
            sample["weight"] = len(group) / n
            out.append(sample)
    return pd.concat(out).sample(frac=1, random_state=2026).reset_index(drop=True)


def search(corpus, meta):
    df = pd.concat([retrieve(k, corpus[k]) for k in meta.index], ignore_index=True)
    sample = draw(df, meta)
    for name, x in [("blocks", df), ("sample", sample)]:
        save(name, x.drop(columns=["text", "lemmas"]))
    sample[["uid", "text"]].to_csv(
        PROC / "reading.csv", index=False, encoding="utf-8-sig"
    )
    return df, sample
