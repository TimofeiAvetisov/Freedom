"""Слепая проверка. Независимый файл создаёт только исследователь."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.corpus import write

FIELDS = ["relevant", "labels", "direction", "voice", "uncertain", "reason"]
CODES = "VRACSFDMPBNX"


def validate(data):
    if data.uid.duplicated().any() or data[FIELDS].isna().any().any():
        raise ValueError("Повтор или пропуск ответа")
    for r in data.itertuples():
        codes = set(r.labels.split())
        if (
            len(codes) != len(r.labels.split())
            or ("X" in codes and r.direction != "independent")
            or not codes
            or not codes <= set(CODES)
            or r.relevant not in (0, 1)
            or r.uncertain not in (0, 1)
            or ("X" in codes) != (r.relevant == 0)
            or (codes & {"X", "N"} and len(codes) > 1)
            or codes == {"B"}
        ):
            raise ValueError(r.uid)
        if (
            r.direction
            not in [
                "cause",
                "reverse",
                "escape",
                "relief",
                "mixed",
                "independent",
                "unclear",
            ]
            or r.voice
            not in ["author", "narrator", "character", "reported", "mixed", "unknown"]
            or not str(r.reason).strip()
        ):
            raise ValueError(r.uid)
    return data


def flags(df):
    out = df.copy()
    for c in CODES:
        out[c] = df.labels.str.split().apply(lambda items, c=c: c in items)
    out["burden"] = out.S | ((out.A | out.C) & out.direction.isin(["cause", "mixed"]))
    return out


def blind(frame, sample, meta):
    # Гарантируем хотя бы одну строку из каждой непустой страты,
    # остаток распределяем случайно без возвращения.
    rng = np.random.default_rng(314159)
    first = [rng.choice(g.index) for _, g in sample.groupby(["id", "route"])]
    rest = rng.choice(sample.index.difference(first), 120 - len(first), replace=False)
    picked = sample.loc[rng.permutation(np.r_[first, rest])].copy()
    picked["code"] = [f"Q{i + 1:03d}" for i in range(len(picked))]
    key = Path("validation/key.csv")
    mapping = picked[["code", "uid"]]
    if key.exists() and not mapping.reset_index(drop=True).equals(pd.read_csv(key)):
        raise ValueError("Изменились номера проверки")
    mapping.to_csv(key, index=False)
    texts = frame[["id", "uid", "text"]].copy()
    texts["left"] = texts.groupby("id").text.shift()
    texts["right"] = texts.groupby("id").text.shift(-1)
    tasks = mapping.merge(texts, on="uid", validate="1:1")
    tasks["source"] = tasks.id.map(meta.title)
    for name in FIELDS:
        tasks[name] = ""
    target = Path("validation/blind.csv")
    if target.exists() and pd.read_csv(target)[FIELDS].notna().any().any():
        print("Бланк содержит ответы, оставлен без изменений")
        return
    tasks[["code", "source", "left", "text", "right"] + FIELDS].to_csv(
        "validation/blind.csv", index=False, encoding="utf-8-sig"
    )
    if not Path("validation/template.csv").exists():
        tasks[["code"] + FIELDS].to_csv(
            "validation/template.csv", index=False, encoding="utf-8-sig"
        )


def compare():
    human = Path("validation/human.csv")
    if not human.exists():
        raise SystemExit("Независимых ответов пока нет. См. validation/guide.md")
    key = pd.read_csv("validation/key.csv")
    responses = pd.read_csv(human)
    if len(responses) != 120 or set(responses.code) != set(key.code):
        raise ValueError("Нужны все 120 уникальных ответов")
    a = flags(
        validate(key.merge(pd.read_csv("data/coding.csv"), on="uid", validate="1:1"))
    )
    b = flags(
        validate(key.merge(responses[["code"] + FIELDS], on="code", validate="1:1"))
    )
    assert len(a) == len(b) == 120 and a.code.equals(b.code)
    results = []
    both = a.relevant.eq(1) & b.relevant.eq(1)
    diff = []
    for col in ["relevant", "direction", "voice", "uncertain", "burden", *CODES]:
        x = a[col].astype(str)
        y = b[col].astype(str)
        masks = {"all": a.code.notna()}
        if col not in ("relevant", "uncertain", "X"):
            masks["both_relevant"] = both
        for scope, mask in masks.items():
            left, right = x[mask], y[mask]
            k = (
                cohen_kappa_score(left, right)
                if len(set(left) | set(right)) > 1
                else np.nan
            )
            results.append(
                {
                    "scope": scope,
                    "item": col,
                    "n": len(left),
                    "agreement": (left == right).mean(),
                    "kappa": k,
                }
            )
        for i in x.index[x != y]:
            diff.append({"code": a.code[i], "item": col, "ai": x[i], "human": y[i]})
    write("agreement", results)
    write("disagreements", pd.DataFrame(diff, columns=["code", "item", "ai", "human"]))
    print("Согласие по 120 строкам записано в results/revision/agreement.csv")
