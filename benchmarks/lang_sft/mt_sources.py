"""Collect African-language transcripts to translate into training data."""
import argparse
import glob
import json

import pyarrow.parquet as pq

from train_asr import clean_text

SOURCES = {"ts": ("anv/tso/train-*.parquet", "transcript"),
           "zu": ("anv/zul/train-*.parquet", "transcript"),
           "st": ("anv/sot/train-*.parquet", "transcript"),
           "tw": ("waxal/data/ASR/aka/aka-train-*.parquet",
                  "transcription")}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.output, "w") as out:
        for lang, (pattern, field) in SOURCES.items():
            seen = set()
            for path in sorted(glob.glob(f"{args.data}/{pattern}")):
                texts = pq.read_table(path, columns=[field])[field]
                for i, text in enumerate(texts.to_pylist()):
                    source = clean_text(text)
                    # Scripted prompts are read by several speakers
                    if "[?]" in (text or "") or source in seen or \
                            not 4 <= len(source.split()) <= 200:
                        continue
                    seen.add(source)
                    row = {"lang": lang, "kind": "train", "source": source,
                           "id": f"{path.rsplit('/', 1)[1]}:{i}"}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(lang, len(seen), flush=True)
