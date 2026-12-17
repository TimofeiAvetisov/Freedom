"""Дизайн-ориентированные оценки на размеченной выборке."""

import numpy as np
import pandas as pd

from src.corpus import OUT, write
from src.retrieval import ROUTES
from src.validation import CODES, flags, validate


def ratio(x, y):
    return x / y if y else np.nan


def quality(g, selected):
    yes = g.relevant.eq(1)
    w = g.weight
    tp = w[selected & yes].sum()
    total = w[yes].sum()
    miss = ~selected & ~yes
    extra = w[miss].max() if miss.any() else 0
    return {
        "tp": (selected & yes).sum(),
        "fp": (selected & ~yes).sum(),
        "fn": (~selected & yes).sum(),
        "found": round(w[selected].sum()),
        "est_tp": tp,
        "est_fp": w[selected & ~yes].sum(),
        "est_fn": total - tp,
        "precision": ratio(tp, w[selected].sum()),
        "recall": ratio(tp, total),
        "recall_one_extra_miss": ratio(tp, total + extra),
    }


def typology(g, keys):
    yes = g[g.relevant == 1]
    for code in [*CODES.replace("X", ""), "burden"]:
        rates = (
            yes.groupby("id").apply(
                lambda p, code=code: np.average(p[code], weights=p.weight)
            )
            if len(yes)
            else pd.Series(dtype=float)
        )
        yield dict(
            **keys,
            item=code,
            n=len(g),
            relevant=len(yes),
            cases=yes[code].sum(),
            authors=yes.author.nunique(),
            authors_with=yes[yes[code]].author.nunique(),
            works=len(rates),
            pooled=ratio(yes.loc[yes[code], "weight"].sum(), yes.weight.sum()),
            equal_work=rates.mean(),
            equal_author=rates.groupby(yes.drop_duplicates("id").set_index("id").author)
            .mean()
            .mean(),
        )


def semantics(sample, meta):
    labels = validate(pd.read_csv("data/coding.csv"))
    if set(labels.uid) != set(sample.uid):
        raise ValueError("Состав выборки изменился")
    data = flags(
        sample[["uid", "id", "route", "weight"]].merge(labels, on="uid", validate="1:1")
    )
    data["tier"] = data.id.map(meta.tier)
    data["author"] = data.id.map(meta.author)
    data["found"] = data.route != "background"
    write("decisions", data)
    scores = []
    typ = []
    runs = []
    for tier, g in data.groupby("tier"):
        for i, mode in enumerate(ROUTES):
            for scope, mask in [
                ("отдельно", g.route == mode),
                ("накопительно", g.route.isin(ROUTES[: i + 1])),
            ]:
                if scope == "накопительно" and mode == "background":
                    continue
                scores.append(
                    dict(
                        tier=tier,
                        scope=scope,
                        mode=mode,
                        n=mask.sum(),
                        **quality(g, mask),
                    )
                )
        for k, part in [("все", g), *g.groupby("id")]:
            for scope, sub in [("рамка", part), ("найдено", part[part.found])]:
                typ.extend(typology(sub, {"tier": tier, "id": k, "scope": scope}))
        changes = [("все", "", g), ("однозначные", "", g[g.uncertain == 0])]
        for key in ["id", "author"]:
            changes.extend((key, k, g[g[key] != k]) for k in g[key].unique())
        for level, k, subset in changes:
            for i, mode in enumerate(ROUTES):
                selected = subset[subset.route.isin(ROUTES[: i + 1])]
                relevant = selected[selected.relevant == 1]
                for term in ["burden", "S"]:
                    hits = relevant[relevant[term]]
                    runs.append(
                        {
                            "tier": tier,
                            "exclude": level,
                            "name": k,
                            "through": mode if i < 4 else "all",
                            "term": term,
                            "relevant": len(relevant),
                            "hits": len(hits),
                            "authors": relevant.author.nunique(),
                            "authors_with": hits.author.nunique(),
                            "share": ratio(hits.weight.sum(), relevant.weight.sum()),
                        }
                    )
    write("retrieval", scores)
    # Нижняя и верхняя трактовки пограничной релевантности.
    extremes = []
    for tier, g in data.groupby("tier"):
        for value in [0, 1]:
            altered = g.copy()
            altered.loc[altered.uncertain == 1, "relevant"] = value
            for i, mode in enumerate(ROUTES[:-1]):
                extremes.append(
                    dict(
                        tier=tier,
                        uncertain_as=value,
                        mode=mode,
                        **quality(altered, altered.route.isin(ROUTES[: i + 1])),
                    )
                )
    write("borderline", extremes)
    write("typology", typ)
    write("robustness", runs)
    write(
        "directions",
        data.groupby(["tier", "relevant", "direction", "voice", "uncertain"])
        .size()
        .rename("n")
        .reset_index(),
    )
    return data


def crosswalk(data):
    assigned = pd.read_csv(OUT / "assignments.csv")
    joined = assigned.merge(
        data[["uid", "labels", "uncertain", "direction", "burden"]],
        on="uid",
        validate="1:1",
    )
    assert len(joined) == data.found.sum()
    long = joined.melt(
        id_vars=["uid", "labels", "uncertain", "direction", "burden"],
        value_vars=[c for c in assigned if c.startswith(("bertopic", "kmeans"))],
        var_name="run",
        value_name="cluster",
    )
    write(
        "cluster_codes",
        flags(long)
        .groupby(["run", "cluster"])
        .agg({"uid": "size", **{k: "sum" for k in [*CODES, "burden", "uncertain"]}})
        .rename(columns={"uid": "coded"})
        .reset_index(),
    )
