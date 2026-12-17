"""Расширенная сборка. Старые редакции сохраняют номера предложений."""

import json
import re
from datetime import date
from hashlib import sha256
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from razdel import sentenize

from src.collect import download
from src.common import CACHE, PROC, RAW
from src.preprocess import WORD, lemma, normalize, prepare

EXTRA = RAW / "extra"
OUT = Path("results/revision")
EXTRA.mkdir(exist_ok=True, parents=True)
OUT.mkdir(exist_ok=True, parents=True)
ROMAN = [
    "I",
    "II",
    "III",
    "IV",
    "V",
    "VI",
    "VII",
    "VIII",
    "IX",
    "X",
    "XI",
    "XII",
    "XIII",
    "XIV",
    "XV",
    "XVI",
    "XVII",
    "XVIII",
    "XIX",
]
PAGES = {
    "trial": range(3, 16),
    "stranger": range(3, 14),
    "human": range(2, 7),
    "myth": range(9, 16),
}


def write(name, rows, index=False):
    pd.DataFrame(rows).to_csv(
        OUT / (name + ".csv"), encoding="utf-8-sig", index=index, float_format="%.9g"
    )


def webtext(k, url):
    for number in ROMAN if k == "ward" else [""]:
        page = download(
            url[:-1] + number if number else url, EXTRA / f"{k}{number}.html"
        )
        soup = BeautifulSoup(page.read_text("utf8"), "html.parser")
        for tag in soup.select("sup,.pagenumber,.mw-editsection"):
            tag.decompose()
        if k == "may":
            ps = soup.select("p")
            start = next(
                i for i, t in enumerate(ps) if "Публикуемый ниже текст Ролло" in t.text
            )
            ps = ps[
                start + 1 : next(
                    i for i, t in enumerate(ps) if "Предисловия и перевод" in t.text
                )
            ]
            assert len(ps) == 15
        elif k == "aph":
            ps = soup.select(".text p")
            start = next(
                i
                for i, t in enumerate(ps)
                if normalize(t.text).startswith("Что такое поэт")
            )
            end = next(i for i, t in enumerate(ps) if "Величие, мудрость" in t.text)
            ps = ps[start:end]
        else:
            ps = soup.select(".indent p")
        assert ps
        for p in ps:
            text = normalize(p.text)
            if not text or text.startswith("I ·"):
                continue
            h = p.find_previous("h3") if k == "serg" else None
            yield normalize(h.text) if h else number or k, text


def join_lines(text):
    return normalize(re.sub(r"(?<=[А-Яа-яё])-\s*\n(?=[а-яё])", "", text))


def frankl():
    import pymupdf

    pdf = download(
        "https://alpinabook.ru/upload/iblock/b83/b8350816b85770b5f3fbf067d6dd60f7.pdf",
        EXTRA / "frankl.pdf",
    )
    with pymupdf.open(pdf) as doc:
        for a, b in [(11, 21), (25, 30)]:
            lines = []
            for page in range(a - 1, b):
                for block in doc[page].get_text("dict")["blocks"]:
                    for line in block.get("lines", []):
                        s = "".join(
                            t["text"]
                            for t in line["spans"]
                            if abs(t["size"] - 11) < 0.2
                        )
                        if s.strip():
                            lines.append(s.strip())
            text = join_lines("\n".join(lines))
            if b == 30:
                text = text[: text.rfind(".") + 1]
            yield f"с. {a}–{b}", text


def pages(k, url):
    import tesserocr
    from PIL import Image

    code = "ASE000000000" + url.rstrip("/").split("-")[-1]
    source = download(
        "https://cdn.ast.ru/v2/" + code + "/read/full?logo_type=ast",
        EXTRA / (k + "pre.html"),
    )
    available = {
        int(n): link
        for link, n in re.findall(
            r'aWowbookPages\[aWowbookPages.length\] = "(?:https:)?(/v2/[^"]+-(\d+)\.png)"',
            source.read_text("utf8"),
        )
    }
    pieces = []
    with tesserocr.PyTessBaseAPI(path=str(CACHE), lang="rus") as engine:
        for i in PAGES[k]:
            link = available[i]
            image = download(
                "https://cdn.ast.ru" + link, EXTRA / (k + "-" + link.rsplit("-", 1)[1])
            )
            cache = CACHE / (sha256(image.read_bytes()).hexdigest() + ".txt")
            if not cache.exists():
                im = Image.open(image).convert("RGB")
                engine.SetImage(im.resize((2 * im.width, 2 * im.height)))
                cache.write_text(engine.GetUTF8Text(), "utf8")
            s = cache.read_text("utf8").strip()
            if k == "human":
                s = "\n".join(
                    t
                    for t in s.split("\n\n")
                    if not re.match(
                        r"\*|\d+ Жан Поль Сартр|Экзистенциализм — это гуманизм [И\d]", t
                    )
                )
                s = s.replace("втом,", "в том,")
            elif k == "trial":
                s = re.sub(r"(?m)^\d+ | (?:\d+|к|и)\Z", "", s).removeprefix(
                    "Под стражей"
                )
            elif k == "stranger":
                s = re.sub(r"\n+(Посторонний .+|\d+ Альбер Камю)$", "", s)
                if i == 3:
                    s = s[s.index("Сегодня") :]
            elif k == "myth":
                s = re.sub(r"^(?:Введение \d+|\d+ Альбер Камю|ВВЕДЕНИЕ)\s*", "", s)
                s = (
                    s.split("' См.: Миф")[0]
                    .replace("Е сть", "Есть")
                    .replace("вто же", "в то же")
                )
            pieces.append(s.strip())
    text = join_lines("\n".join(pieces))
    if k == "human":
        text = text[: text.index("Это означает следующее")]
    if k == "trial":
        text = text[: text.rindex("Тут и все жильцы")]
    yield k, text.strip()


def assemble():
    prepare()
    meta = pd.read_csv("data/baseline.csv").set_index("id")
    meta["tier"] = "основа"
    for k, t in [
        ("ush3", "контроль"),
        ("escape", "проба"),
        ("man", "проба"),
        ("sch", "часть"),
    ]:
        meta.loc[k, "tier"] = t
    corpus = {
        k: json.loads((PROC / f"{k}.json").read_text("utf8"))["sentences"]
        for k in meta.index
    }
    extra = pd.read_csv("data/additions.csv").set_index("id")
    for k, row in extra.iterrows():
        ps = list(
            pages(k, row.url)
            if k in PAGES
            else frankl()
            if k == "frankl"
            else webtext(k, row.url)
        )
        text = "\n".join(s for h, s in ps)
        (PROC / f"{k}.txt").write_text(text, "utf8")
        sentences = [
            [h, s.text, [lemma(w.lower()) for w in WORD.findall(s.text)]]
            for h, p in ps
            for s in sentenize(p)
            if WORD.search(s.text)
        ]
        corpus[k] = sentences
        (PROC / f"{k}.json").write_text(
            json.dumps({"sentences": sentences}, ensure_ascii=False), "utf8"
        )
        extra.loc[k, "sha256"] = sha256(text.encode()).hexdigest()
        extra.loc[k, "words"] = sum(len(w) for _, _, w in sentences)
        extra.loc[k, "retrieved"] = date.fromtimestamp(
            max(f.stat().st_mtime for f in EXTRA.glob(k + "*"))
        ).isoformat()
        print(k, int(extra.loc[k, "words"]), text[:35], text[-35:], flush=True)
    meta = pd.concat([meta, extra])
    meta.words = meta.words.astype(int)
    lock = Path("data/edition.csv")
    if lock.exists():
        ref = pd.read_csv(lock).set_index("id")
        if not ref.sha256.equals(meta.sha256):
            raise ValueError(
                "Изменилась редакция. Требуется сверка источника и позиций."
            )
    meta.to_csv("data/metadata.csv", encoding="utf-8-sig")
    return corpus, meta
