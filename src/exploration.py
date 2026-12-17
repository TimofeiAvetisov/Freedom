"""Проверка заимствований и устойчивости. Кластеры не заменяют разметку."""

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from src.common import content
from src.corpus import write
from src.embeddings import encode
from src.retrieval import lexical


def ngrams(words, n=6):
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def intertext(corpus):
    # Оставляем IDF неизменной, воспроизводим исходную матрицу десяти книг.
    def text(k, omit=frozenset(), chapter=None):
        return " ".join(
            w
            for i, (h, t, ws) in enumerate(corpus[k], 1)
            if "свобода" in ws
            and i not in omit
            and (chapter is None or ("инквизитор" in h.lower()) == chapter)
            for w in content(ws)
            if w != "свобода"
        )

    vec = TfidfVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True
    )
    vec.fit([text(k) for k in pd.read_csv("data/baseline.csv").id])
    novel = set().union(*(ngrams(ws) for h, t, ws in corpus["brothers"]))
    matches = {i for i, (h, t, ws) in enumerate(corpus["ber"], 1) if ngrams(ws) & novel}
    names = {
        i
        for i, (h, t, w) in enumerate(corpus["ber"], 1)
        if re.search("инквизитор|достоевск|карамазов", t, re.IGNORECASE)
    }
    direct = {3056}
    attributed = direct | {2201, 3057, 3058} | matches
    named = attributed | names
    around = {i + d for i in named for d in range(-5, 6)}
    stages = {
        "все": set(),
        "прямая цитата": direct,
        "также пересказы и совпадения": attributed,
        "также имена": named,
        "также ±5 предложений": around,
    }
    write(
        "references_audit",
        [
            {
                "sid": i,
                "match": i in matches,
                "mention": i in names,
                "reported": i in {2201, 3057, 3058},
                "noun": "свобода" in corpus["ber"][i - 1][2],
            }
            for i in sorted(named)
        ],
    )
    rows = []
    for name, omit in stages.items():
        for group, flag in [("роман", None), ("глава", True), ("без главы", False)]:
            x = vec.transform([text("ber", omit), text("brothers", chapter=flag)])
            rows.append(
                {
                    "step": name,
                    "selection": group,
                    "removed": sum(
                        i in omit and "свобода" in w
                        for i, (_, _, w) in enumerate(corpus["ber"], 1)
                    ),
                    "cosine": cosine_similarity(x)[0, 1],
                }
            )
    write("intertext", rows)


def pair_mean(x):
    # Средний косинус всех различных пар без квадратичной матрицы.
    n = len(x)
    return (np.square(x.sum(axis=0)).sum() - np.square(x).sum()) / (n * (n - 1))


def cluster(frame, meta):
    import umap
    from bertopic import BERTopic
    from hdbscan import HDBSCAN

    part = frame[frame.route != "background"].copy().reset_index(drop=True)
    part["author"] = part.id.map(meta.author)
    texts = part.text.tolist()
    x = normalize(encode("embedding", texts)[0])
    masked = [
        re.sub(r"\bсвобод(?:а|у|ой|ою|е|ы|ам|ами|ах)?\b", "", s, flags=re.IGNORECASE)
        for s in texts
    ]
    z = normalize(encode("embedding", masked)[0])
    rows = []
    groups = []
    assign = part[["uid", "id", "author", "route"]].copy()
    for name, data in [
        ("все", np.ones(len(part), bool)),
        ("с существительным", part.noun.to_numpy()),
    ]:
        rows.append(
            {
                "group": name,
                "n": data.sum(),
                "before": pair_mean(x[data]),
                "after": pair_mean(z[data]),
                "self_cosine": (x[data] * z[data]).sum(axis=1).mean(),
            }
        )
    write("masking", rows)
    docs = [
        " ".join(t for t in content(words) if not lexical(t)) for words in part.lemmas
    ]
    for method in ["bertopic", "kmeans"]:
        for i, (seed, size, vectors) in enumerate(
            [(42, 12, x), (43, 12, x), (42, 18, x), (42, 12, z)]
        ):
            if method == "bertopic":
                model = BERTopic(
                    language="multilingual",
                    umap_model=umap.UMAP(
                        n_neighbors=15,
                        n_components=5,
                        metric="cosine",
                        min_dist=0,
                        random_state=seed,
                        n_jobs=1,
                    ),
                    hdbscan_model=HDBSCAN(min_cluster_size=size, min_samples=5),
                    vectorizer_model=CountVectorizer(
                        tokenizer=str.split, token_pattern=None
                    ),
                )
                labels = np.asarray(
                    model.fit_transform(docs, embeddings=vectors.copy())[0]
                )
            else:
                size = 8 if i == 2 else 6
                with threadpool_limits(1):
                    labels = KMeans(
                        n_clusters=size, n_init=10, random_state=seed
                    ).fit_predict(vectors)
            if not i:
                base = labels
            name = f"{method}_{i}"
            assign[name] = labels
            for label in sorted(set(labels)):
                group = assign[labels == label]
                terms = (
                    " ".join(t for t, _ in model.get_topic(label))
                    if method == "bertopic"
                    else " ".join(
                        t
                        for t, n in Counter(
                            t for idx in group.index for t in docs[idx].split()
                        ).most_common(10)
                    )
                )
                groups.append(
                    {
                        "run": name,
                        "cluster": label,
                        "n": len(group),
                        "top_author": group.author.value_counts().index[0],
                        "share": group.author.value_counts(normalize=True).max(),
                        "terms": terms,
                    }
                )
            keep = (base != -1) & (labels != -1)
            rowsum = {
                "run": name,
                "seed": seed,
                "size": size,
                "masked": i == 3,
                "clusters": len(set(labels) - {-1}),
                "noise": (labels == -1).sum(),
                "ari": adjusted_rand_score(base, labels),
                "common": keep.sum(),
                "ari_inliers": adjusted_rand_score(base[keep], labels[keep])
                if keep.sum() > 1
                else np.nan,
            }
            if name == "bertopic_0":
                stats = []
            stats.append(rowsum)
    write("stability", stats)
    write("clusters", groups)
    write("assignments", assign)
    long = assign.melt(
        id_vars=["uid", "id", "author", "route"], var_name="run", value_name="cluster"
    )
    write(
        "cluster_sources",
        long.groupby(["run", "cluster", "author", "id"])
        .size()
        .rename("n")
        .reset_index(),
    )
