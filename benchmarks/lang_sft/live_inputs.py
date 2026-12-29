"""Build translation inputs from live transcripts of the narratives.

Committed text goes through CODA's sentence buffer, then short sentences are
joined with the next ones until there are enough words. Each minimum number
of words becomes its own kind of input, to compare how much context helps.
"""
import argparse
import json
from pathlib import Path

from mt_inputs import BENCH
from coda.translate.sentences import SentenceBuffer


def sentences(committed):
    buffer, pieces = SentenceBuffer(), []
    for i, text in enumerate(committed):
        buffer.add(text, i, i)
        if buffer.ready:
            pieces.append(buffer.take()[0])
    if buffer.has_pending:
        pieces.append(buffer.take()[0])
    return pieces


def join(pieces, words):
    """Join pieces until each has the given number of words."""
    joined, current = [], []
    for piece in pieces:
        current.append(piece)
        if len(" ".join(current).split()) >= words:
            joined.append(" ".join(current))
            current = []
    return joined + ([" ".join(current)] if current else [])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcripts", nargs="+", type=Path,
                        help="stream_narratives.py outputs, <lang>-*.json")
    parser.add_argument("--words", nargs="+", type=int,
                        default=[1, 15, 30, 60])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cases = json.loads(
        (BENCH / "data/ts/references/cases_ts.json").read_text())
    english = {c["case_id"]: c["narrative"] for c in cases}
    with open(args.output, "w") as out:
        for path in args.transcripts:
            lang, name = path.stem.split("-", 1)
            for row in json.loads(path.read_text()):
                pieces = sentences(row["committed"])
                for words in args.words:
                    for i, text in enumerate(join(pieces, words)):
                        out.write(json.dumps({
                            "lang": lang, "kind": f"case-{name}-{words}w",
                            "id": f"{row['case']}/{i}", "source": text,
                            "english": english[row["case"]]},
                            ensure_ascii=False) + "\n")
