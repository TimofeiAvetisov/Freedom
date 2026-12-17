"""Запуск из корня репозитория."""

import argparse
import os
from pathlib import Path


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["all", "prepare", "blind", "analysis", "agreement"],
        default="all",
    )
    stage = parser.parse_args().stage
    if stage == "agreement":
        from src.validation import compare

        compare()
        return
    if stage in {"all", "prepare", "blind", "analysis"}:
        from src.corpus import assemble

        corpus, meta = assemble()
        if stage == "prepare":
            return
        from src.exploration import cluster, intertext
        from src.inference import local_tests, summarize
        from src.retrieval import search
        from src.semantics import crosswalk, semantics
        from src.validation import blind

        frame, sample = search(corpus, meta)
        blind(frame, sample, meta)
        if stage == "blind":
            return
        summarize(corpus, meta, frame)
        local_tests(corpus, meta)
        intertext(corpus)
        data = semantics(sample, meta)
        from src.charts import charts

        charts()
        if stage == "all":
            cluster(frame, meta)
            crosswalk(data)
        print("Готово. См. results/revision")
        return


if __name__ == "__main__":
    main()
