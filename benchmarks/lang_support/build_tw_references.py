"""Build data/tw/references/cases_tw.json from the supplied Twi narratives.

Reads the .docx files in data/tw/originals/narratives and writes their text
unchanged, keyed by case. From the repo root:

    PYTHONPATH="$PYTHONPATH:benchmarks/lang_support" \
        python benchmarks/lang_support/build_tw_references.py
"""
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from languages.tw import case_id

DATA = Path(__file__).parent / "data" / "tw"
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def read_docx(path):
    """Return a .docx file's paragraphs joined by spaces."""
    root = ElementTree.fromstring(
        zipfile.ZipFile(path).read("word/document.xml"))
    paragraphs = ("".join(t.text or "" for t in p.iter(f"{WORD_NS}t"))
                  for p in root.iter(f"{WORD_NS}p"))
    return " ".join(p.strip() for p in paragraphs if p.strip())


def main():
    cases = {}
    for path in sorted((DATA / "originals" / "narratives").glob("*.docx")):
        case = case_id(path)
        if case in cases:
            raise ValueError(f"Duplicate narrative for {case!r}: {path}")
        cases[case] = read_docx(path)
    out = DATA / "references" / "cases_tw.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(
        [{"case_id": case, "tw_narrative": cases[case]}
         for case in sorted(cases)],
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(cases)} narratives -> {out}")


if __name__ == "__main__":
    main()
