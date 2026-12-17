import csv
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import pymorphy3
from bs4 import BeautifulSoup
from razdel import sentenize

from src.collect import PAGES, collect
from src.common import CACHE, CFG, META, PROC, save

WORD = re.compile("[а-яёА-ЯЁ]+")
MORPH = pymorphy3.MorphAnalyzer()


def normalize(s):
    return " ".join(
        unicodedata.normalize("NFC", s)
        .replace("\u00ad", "")
        .replace("\u0301", "")
        .split()
    )


@lru_cache(None)
def lemma(w):
    base = MORPH.parse(w.lower())[0].normal_form
    return "счастье" if base == "счастие" else base


def fiction(path):
    root = ET.parse(path)
    for t in root.iter():
        t.tag = t.tag.split("}")[-1]
    main = max(
        root.find("body").findall("section"), key=lambda t: len(list(t.iter("p")))
    )
    chapter = ""
    for part in main.findall("section")[1:]:
        if "Комментарии" in "".join(part.find("title").itertext()):
            continue
        in_notes = False
        for node in part.iter():
            if node.tag in ("title", "subtitle"):
                in_notes = False
                chapter = normalize("".join(node.itertext()))
                for sub in node.iter("p"):
                    sub.tag = "heading"
            if node.tag != "p" or in_notes:
                continue
            if any(
                "#_ftnref" in v or "#_ftref" in v
                for a in node.iter("a")
                for v in a.attrib.values()
            ):
                in_notes = path.stem in ("crime", "notes")
                continue
            for a in node.iter("a"):
                if re.fullmatch(r"[\[\]{}0-9*]+", "".join(a.itertext())):
                    a.text = ""
            for sub in node.iter("sup"):
                sub.text = ""
            s = normalize("".join(node.itertext()))
            if s:
                yield chapter, s


def html(path, k):
    soup = BeautifulSoup(path.read_text("utf8"), "html.parser")
    root = max(
        soup.select(".book" if k in ("ber", "ush3") else ".mw-parser-output .text"),
        key=lambda t: len(t.text),
    )
    for tag in root.select(
        ".note, .pagenumber, sup, .mw-editsection, .reference, .noprint, style, script"
    ):
        tag.decompose()
    chapter = "§ 55" if k == "sch" else ""
    for t in root.select("h2,h3,h4,p"):
        s = normalize(t.get_text())
        if t.name != "p":
            chapter = s
        elif s and s != "Примечания" and not s.startswith("Содержание"):
            yield chapter, s


def ocr(files, k):
    import tesserocr
    from PIL import Image

    pages = {}
    with tesserocr.PyTessBaseAPI(path=str(CACHE), lang="rus") as api:
        for p, f in zip(PAGES[k], files):
            out = CACHE / (sha256(f.read_bytes()).hexdigest() + ".txt")
            if not out.exists():
                im = Image.open(f).convert("RGB")
                api.SetImage(im.resize((im.width * 2, im.height * 2)))
                out.write_text(api.GetUTF8Text(), "utf8")
            text = out.read_text("utf8").strip()
            pages[p] = re.sub(
                r"\n+(?:(?:Бегство от свободы|Человек для себя) (?:\d+|И)|\d+ Эрих Фромм|Эрих Фромм)$",
                "",
                text,
            )
    ranges = (
        [(7, 8, "Мне доставляет"), (10, 14, None), (15, 15, "Полное")]
        if k == "escape"
        else [(5, 9, "Я не могу в достаточной"), (12, 15, "Ното")]
    )
    for start, end, stop in ranges:
        text = "\n".join(pages[i] for i in range(start, end + 1))
        if stop:
            text = text[: text.index(stop)]
        text = re.sub(
            r"^Предисловие[^\n]*\n+|^Г\. Свобода —\nпсихологическая проблема\?\n+",
            "",
            text,
        )
        text = re.sub(r"(?<=[а-яё])-\s*\n(?=[а-яё])", "", text)
        text = text.replace("пренебрегтем", "пренебрег тем").replace(
            "3. Фрейд", "З. Фрейд"
        )
        text = re.sub("«Бегств[оае] от свободы»", "", normalize(text))
        yield f"с. {start}–{end}", normalize(text)


def prepare():
    corrections = Path("data/corrections.csv")
    with corrections.open(encoding="utf8") as fp:
        overrides = {
            (r["id"], int(r["token"])): (r["form"], r["lemma"])
            for r in csv.DictReader(fp)
        }
    docs = {}
    contexts = []
    samples = []
    kwic = []
    chunks = []
    meta = META.drop(columns="asset").copy()
    for k in META.index:
        files, date = collect(k)
        paragraphs = list(
            ocr(files, k)
            if k in PAGES
            else html(files[0], k)
            if files[0].suffix == ".html"
            else fiction(files[0])
        )
        text = "\n".join(s for _, s in paragraphs)
        digest = sha256(text.encode()).hexdigest()
        (PROC / f"{k}.txt").write_text(text, "utf8")
        cache = PROC / f"{k}.json"
        key = sha256(
            (digest + str([h for h, _ in paragraphs])).encode()
            + Path(__file__).read_bytes()
            + corrections.read_bytes()
        ).hexdigest()
        if (
            cache.exists()
            and (obj := json.loads(cache.read_text("utf8")))["key"] == key
        ):
            sentences = obj["sentences"]
        else:
            sentences = []
            offset = 0
            for h, p in paragraphs:
                for sent in sentenize(p):
                    tokens = WORD.findall(sent.text)
                    if tokens:
                        lemmas = [lemma(w.lower()) for w in tokens]
                        for j, w in enumerate(tokens):
                            key_position = (k, offset + j + 1)
                            if key_position in overrides:
                                form, fixed = overrides[key_position]
                                assert w.lower() == form
                                lemmas[j] = fixed
                        offset += len(tokens)
                        sentences.append([h, sent.text, lemmas])
            cache.write_text(
                json.dumps({"key": key, "sentences": sentences}, ensure_ascii=False),
                "utf8",
            )
        words = []
        original = []
        lens = []
        chapter_hits = 0
        for i, (h, s, lemmas) in enumerate(sentences, 1):
            lens.append(len(lemmas))
            if "свобода" in lemmas:
                pos = len(words) + lemmas.index("свобода")
                contexts.append(
                    {
                        "id": k,
                        "sid": i,
                        "chapter": h,
                        "text": s,
                        "words": lemmas,
                        "pos": pos,
                    }
                )
                if "инквизитор" in h.lower():
                    chapter_hits += lemmas.count("свобода")
            words.extend(lemmas)
            original.extend(WORD.findall(s))
        assert len(words) == len(original) and len(words) > 700
        if k == "brothers":
            assert chapter_hits > 10
        lock = Path("data/checksums.csv")
        if lock.exists():
            with lock.open(encoding="utf-8-sig") as fp:
                expected = dict(list(csv.reader(fp))[1:])
            if digest != expected[k]:
                raise ValueError(
                    f"{k}: получен другой текст. Проверьте редакцию и разметку перед обновлением data/checksums.csv"
                )
        docs[k] = {"words": words, "lens": lens}
        for name, v in [("retrieved", date), ("sha256", digest), ("words", len(words))]:
            meta.loc[k, name] = v
        print(
            k,
            len(words),
            words.count("свобода"),
            chapter_hits,
            words[:5],
            words[-6:],
            flush=True,
        )
        for target in CFG["concepts"]:
            indices = [i for i, w in enumerate(words) if w == target]
            for i in indices[:2] if k not in PAGES else []:
                kwic.append(
                    {
                        "id": k,
                        "token": i + 1,
                        "target": target,
                        "left": " ".join(original[max(0, i - 6) : i]),
                        "form": original[i],
                        "right": " ".join(original[i + 1 : i + 7]),
                    }
                )
        for offset in range(0, len(words), CFG["chunk"]):
            chunk = words[offset : offset + CFG["chunk"]]
            chunks.append(
                {
                    "id": k,
                    "start": offset + 1,
                    "length": len(chunk),
                    "freedom": chunk.count("свобода"),
                }
            )
        for i in [0, len(words) // 2, len(words) - 8]:
            samples.append(
                {
                    "id": k,
                    "token": i + 1,
                    "source": " ".join(original[i : i + 7]),
                    "lemmas": " ".join(words[i : i + 7]),
                }
            )
    meta.words = meta.words.astype(int)
    meta.to_csv("data/baseline.csv", encoding="utf-8-sig")
    save("kwic", kwic)
    save("chunks", chunks)
    save("quality", [s for s in samples if s["id"] not in PAGES])
    (PROC / "quality.json").write_text(json.dumps(samples, ensure_ascii=False), "utf8")
    (PROC / "contexts.json").write_text(
        json.dumps(contexts, ensure_ascii=False), "utf8"
    )
    return docs, contexts
