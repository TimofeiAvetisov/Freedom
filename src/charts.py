"""Две иллюстрации основного ряда."""

import numpy as np
import pandas as pd

from src.common import plt
from src.corpus import OUT


def charts():
    def table(name):
        return pd.read_csv(OUT / (name + ".csv"))

    def canvas(title, subtitle):
        fig, ax = plt.subplots(figsize=(10, 5.4))
        fig.subplots_adjust(left=0.245, right=0.94, top=0.76, bottom=0.16)
        fig.text(0.045, 0.90, title, size=17, weight="bold", color="#14344B")
        fig.text(0.045, 0.83, subtitle, size=11, color="#476173")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelcolor="#14344B", labelsize=11)
        ax.grid(axis="x", color="#dbe4e8")
        ax.set_axisbelow(True)
        return fig, ax

    def finish(fig, name, note):
        fig.text(0.045, 0.038, note, color="#476173", size=10)
        fig.savefig(OUT / (name + ".png"), dpi=145, facecolor="white")
        plt.close(fig)

    fig, ax = canvas(
        "Какие фрагменты добавляет каждый способ поиска",
        "Девять полных текстов   /   131 прочитанный блок   /   предварительная разметка ИИ",
    )
    df = table("retrieval").query("tier=='основа' and scope=='отдельно'")
    ys = np.arange(len(df))
    for y, r in enumerate(df.itertuples()):
        ax.barh(y, r.tp, color="#136e69", height=0.6)
        ax.barh(y, r.fp, left=r.tp, color="#e3c7ab", height=0.6)
        ax.text(
            r.tp / 2,
            y,
            str(r.tp),
            color="white",
            ha="center",
            va="center",
            weight="bold",
        )
        if r.fp:
            ax.text(
                r.tp + r.fp / 2,
                y,
                str(r.fp),
                color="#402819",
                ha="center",
                va="center",
                weight="bold",
            )
    ax.set_yticks(
        ys,
        [
            "Существительное",
            "Остальная лексика",
            "Словарь",
            "Только векторы",
            "Пропущенный фон",
        ],
    )
    ax.invert_yaxis()
    ax.set_xticks(range(0, 37, 6))
    ax.legend(
        ["Релевантны", "Не относятся к теме"],
        ncol=2,
        loc="lower right",
        frameon=False,
        bbox_to_anchor=(1, 1),
    )
    finish(
        fig,
        "sample",
        "Группы не пересекаются. Числа до взвешивания. На один фоновый блок приходится до 1 444 блоков корпуса.",
    )
    fig, ax = canvas(
        "Как меняется эффект при исключении одного автора",
        "Средняя разница с локальным фоном в процентных пунктах   /   окно ±10 слов",
    )
    df = table("sensitivity").query("mode=='family' and r==10")
    ax.axvline(0, color="#879197", lw=1)
    for y, o in enumerate(df.outcome.unique()):
        vals = df[df.outcome == o]
        x = vals.loc[vals.excluded == "автор", "effect_pp"]
        point = vals.loc[vals.excluded == "все", "effect_pp"].item()
        ax.plot([x.min(), x.max()], [y, y], lw=2, color="#a6b2b8")
        ax.scatter(
            x,
            [y] * len(x),
            s=65,
            facecolor="white",
            edgecolor="#638396",
            label="Без одного автора" if not y else None,
            zorder=2,
        )
        ax.scatter(
            [point],
            [y],
            s=90,
            color="#b34924",
            marker="D",
            label="Все пять авторов" if not y else None,
            zorder=3,
        )
    ax.set_yticks(range(4), [o.capitalize() for o in df.outcome.unique()])
    ax.set_ylim(3.4, -0.4)
    ax.margins(x=0.08)
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    finish(
        fig,
        "effects",
        "Справа от нуля соседство чаще ожидаемого. Отрезки показывают разброс пяти пересчётов без одного автора.",
    )
