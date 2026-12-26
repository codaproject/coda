"""Build the translation test set: FLORES, case narratives, site transcripts.

FLORES and the narratives have English references. Each is also rendered the
way the app sends it to the translator, as unpunctuated 40-word chunks, using
speech model output for the narratives.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

BENCH = Path(__file__).parents[1] / "lang_support"
FLORES = {"ts": "tso_Latn", "zu": "zul_Latn", "st": "sot_Latn",
          "tw": "twi_Latn"}
ASR = {"ts": "anv-tso-turbo", "zu": "anv-zul-turbo", "st": "anv-sot-turbo",
       "tw": "omniasr-llm-3b"}
CHUNK_WORDS = 40


def strip(text):
    text = re.sub(r"(?<!\w)['’]|['’](?!\w)", " ", text.lower())
    return " ".join(re.sub(r"[^\w\s'’-]", " ", text).split())


def chunks(text):
    words = text.split()
    return [" ".join(words[i:i + CHUNK_WORDS])
            for i in range(0, len(words), CHUNK_WORDS)]


def flores(n):
    url = "hf://datasets/mteb/flores/devtest.parquet"
    frame = pd.read_parquet(url).head(n)
    for lang, code in FLORES.items():
        source = frame[code].tolist()
        english = frame["eng_Latn"].tolist()
        for i, (s, e) in enumerate(zip(source, english)):
            yield lang, "flores", str(i), s, e
        for i in range(0, n, 2):
            yield (lang, "flores_asr", str(i),
                   strip(" ".join(source[i:i + 2])),
                   " ".join(english[i:i + 2]))


def narratives(twi_references):
    english = {}
    for lang in FLORES:
        path = twi_references if lang == "tw" else \
            BENCH / f"data/{lang}/references/cases_{lang}.json"
        cases = json.loads(Path(path).read_text())
        if lang == "ts":
            english = {c["case_id"]: c["narrative"] for c in cases}
        result = BENCH / f"results/{lang}/transcripts_{ASR[lang]}.json"
        spoken = {c["case_id"]: c["hyp"]
                  for c in json.loads(result.read_text())["clips"]}
        for case in cases:
            name = case["case_id"]
            reference = english[name]
            yield lang, "case", name, case[f"{lang}_narrative"], reference
            yield lang, "case_asr", name, spoken[name], reference
            for i, chunk in enumerate(chunks(spoken[name])):
                yield lang, "case_asr40", f"{name}/{i}", chunk, reference


def site(directory):
    for path in sorted(Path(directory).glob("*.rtf")):
        text = subprocess.run(["textutil", "-convert", "txt", "-stdout",
                               str(path)], capture_output=True, text=True,
                              check=True).stdout
        source = max(text.split("\n")[1:4], key=len).strip()
        name = re.search(r"CODA\d+", path.name)[0]
        yield "ts", "site", name, source, None
        for i, chunk in enumerate(chunks(source)):
            yield "ts", "site40", f"{name}/{i}", chunk, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--twi-references", required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--flores", type=int, default=300)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [*flores(args.flores), *narratives(args.twi_references),
            *site(args.site)]
    with open(args.output, "w") as out:
        for lang, kind, name, source, english in rows:
            out.write(json.dumps(
                {"lang": lang, "kind": kind, "id": name, "source": source,
                 "english": english}, ensure_ascii=False) + "\n")
    print(pd.Series([(r[0], r[1]) for r in rows]).value_counts())
