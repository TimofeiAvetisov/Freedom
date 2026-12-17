import re
import urllib.request as url
from datetime import date
from hashlib import sha256
from time import sleep
from urllib.parse import quote

from src.common import CACHE, META, RAW

PAGES = {"escape": [7, 8, *range(10, 16)], "man": [*range(5, 10), *range(12, 16)]}


def download(link, path, digest=None):
    if not path.exists():
        tmp = path.with_suffix(".part")
        for attempt in range(3):
            try:
                req = url.Request(
                    quote(link, safe=":/;()?=&%"),
                    headers={
                        "User-Agent": "FreedomCorpus/1.0 (university corpus research)"
                    },
                )
                with url.urlopen(req, timeout=90) as response, tmp.open("wb") as out:
                    for block in iter(lambda: response.read(256 * 1024), b""):
                        out.write(block)
                if tmp.stat().st_size < 200:
                    raise ValueError("Пустой ответ")
                tmp.replace(path)
                break
            except (OSError, ValueError) as error:
                if attempt == 2:
                    raise RuntimeError(f"Не удалось получить {link}") from error
                sleep(2**attempt)
    if digest and sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Проверьте контрольную сумму {path}")
    return path


def collect(k):
    row = META.loc[k]
    if k in PAGES:
        download(
            "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/rus.traineddata",
            CACHE / "rus.traineddata",
            "e16e5e036cce1d9ec2b00063cf8b54472625b9e14d893a169e2b0dedeB4df225".lower(),
        )
        files = [RAW / f"{k}{p:02}.png" for p in PAGES[k]]
        if not all(f.exists() for f in files):
            code = "ASE000000000" + row.asset
            preview = download(
                f"https://cdn.ast.ru/v2/{code}/read/full?logo_type=ast",
                RAW / (k + ".html"),
            )
            # Только те страницы, которые перечислены в открытом отрывке издателя.
            urls = dict(
                re.findall(
                    r'aWowbookPages\[aWowbookPages.length\] = "https:(/v2/[^"]+-(\d+)\.png)"',
                    preview.read_text("utf8"),
                )
            )
            for p, f in zip(PAGES[k], files):
                link = next((a for a, b in urls.items() if int(b) == p), None)
                if not link:
                    raise ValueError("Изменился отрывок АСТ")
                download("https://cdn.ast.ru" + link, f)
    elif row.asset == "html":
        files = [download(row.url, RAW / (k + ".html"))]
    else:
        dest = RAW / (k + ".fb2")
        if not dest.exists():
            page = download(row.url, RAW / (k + ".html"))
            link = re.search(r'class="fb2" href="([^"]+)"', page.read_text("utf8"))
            if not link or row.asset not in link[1]:
                raise ValueError(f"Изменилась ссылка {k}")
            download(link[1], dest)
        files = [dest]
    return files, date.fromtimestamp(max(f.stat().st_mtime for f in files)).isoformat()
