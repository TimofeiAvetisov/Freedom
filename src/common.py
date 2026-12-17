from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CFG = yaml.safe_load(Path("config.yaml").read_text("utf8"))
RAW = Path("data/raw")
PROC = Path("data/processed")
TAB = Path("results/tables")
FIG = Path("results/figures")
CACHE = Path(".cache")
for folder in (RAW, PROC, TAB, FIG, CACHE):
    folder.mkdir(parents=True, exist_ok=True)
META = pd.read_csv("data/sources.csv", dtype=str).set_index("id")
SHORT = dict(
    zip(
        META.index,
        [
            "Подполье",
            "Преступление",
            "Бесы",
            "Карамазовы",
            "Мир, § 55",
            "По ту сторону",
            "Философия свободы",
            "Пед. антропология",
            "Бегство*",
            "Для себя*",
        ],
        strict=True,
    )
)
STOP = set(CFG["stop"].split())
COLORS = {"Литература": "#ad4934", "Философия": "#245884", "Психология": "#007565"}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 15,
        "text.color": "#172f42",
    }
)


def save(name, rows, index=False):
    pd.DataFrame(rows).to_csv(
        TAB / (name + ".csv"), index=index, float_format="%.7g", encoding="utf-8-sig"
    )


def plot(name):
    plt.savefig(FIG / (name + ".png"), dpi=145, bbox_inches="tight", pad_inches=0.22)
    plt.close()


def content(words):
    return [x for x in words if x not in STOP and len(x) > 1]


def groups():
    yield "all", "Весь корпус", list(META.index)
    for col in ["author", "genre"]:
        for key, df in META.groupby(col, sort=False):
            yield col + "_" + df.index[0], key, list(df.index)


def window(words, i, r):
    return words[max(0, i - r) : i] + words[i + 1 : i + 1 + r]


def heat(data, title, name, fmt=".1f", size=(11, 5)):
    _fig, ax = plt.subplots(figsize=size)
    a = data.to_numpy()
    im = ax.imshow(a, aspect="auto", cmap="GnBu", vmin=0)
    ax.set_xticks(range(len(data.columns)), data.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(data.index)), data.index)
    for (i, j), v in np.ndenumerate(a):
        ax.text(
            j,
            i,
            format(v, fmt),
            ha="center",
            va="center",
            color="white" if im.norm(v) > 0.68 else "#102634",
            fontsize=9,
        )
    ax.set_title(title, loc="left")
    plot(name)
