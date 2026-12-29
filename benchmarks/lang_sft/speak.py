"""Speak written interviews with synthetic voices, as speech training data.

The recordings we train on have few words for symptoms and their course.
Passages are cut between sentences, which their translations share, and the
voices are varied in speed and pitch.
"""
import argparse
import io
import json
import random
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoTokenizer, VitsModel

from audio import RATE

VOICES = {"tw": ["UBC-NLP/Simba-TTS-twi-asanti",
                 "UBC-NLP/Simba-TTS-twi-akuapem",
                 "FarmerlineML/main_twi_TTS", "facebook/mms-tts-aka"],
          "st": ["UBC-NLP/Simba-TTS-sot"],
          "ts": ["facebook/mms-tts-tso"]}
MAX_SECONDS = 28


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def pieces(row, words):
    """Return (source, english) parts of up to `words` words."""
    source, english = sentences(row["source"]), sentences(row["english"])
    # The voices skip digits
    if len(source) != len(english) or re.search(r"\d", row["source"]):
        return []
    parts, size = [], 0
    for pair in zip(source, english):
        length = len(pair[0].split())
        if not parts or size + length > words:
            parts.append([])
            size = 0
        parts[-1].append(pair)
        size += length
    return [tuple(" ".join(side) for side in zip(*part)) for part in parts]


def vary(audio, rng):
    """Shift pitch and speed together, as by a larger or smaller speaker."""
    return resample_poly(audio, rng.randint(88, 114), 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interviews", required=True)
    parser.add_argument("--lang", required=True, choices=VOICES)
    parser.add_argument("--agreement", type=float, default=45)
    parser.add_argument("--limit", type=int, default=8000)
    parser.add_argument("--part", type=int, default=0,
                        help="Which part of the passages to speak")
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rng = random.Random(0)
    rows = [r for r in map(json.loads, open(args.interviews))
            if r["lang"] == args.lang and r["agreement"] >= args.agreement
            # Held out for testing
            and int(r["id"].split("-")[1]) % 60]
    texts = [(row["id"], *part) for row in rows
             for part in pieces(row, rng.randint(12, 55))]
    rng.shuffle(texts)
    texts = texts[:args.limit][args.part::args.parts]
    rng.seed(args.part)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = []
    for n, name in enumerate(VOICES[args.lang]):
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = VitsModel.from_pretrained(name).to(device).eval()
        for i, (key, source, english) in enumerate(
                texts[n::len(VOICES[args.lang])]):
            model.speaking_rate = rng.uniform(0.8, 1.2)
            model.noise_scale = rng.uniform(0.5, 0.9)
            tokens = tokenizer(source, return_tensors="pt").to(device)
            with torch.inference_mode():
                audio = model(**tokens).waveform[0].cpu().float().numpy()
            audio = vary(audio, rng)
            if not 1 < len(audio) / RATE < MAX_SECONDS or \
                    not np.isfinite(audio).all():
                continue
            encoded = io.BytesIO()
            sf.write(encoded, audio / np.abs(audio).max() * 0.9, RATE,
                     format="FLAC")
            out.append({"id": key, "voice": name, "lang": args.lang,
                        "audio": {"bytes": encoded.getvalue(), "path": None},
                        "transcript": source, "english": english,
                        "seconds": len(audio) / RATE})
            if i % 500 == 0:
                print(name, i, flush=True)
    print(len(out), "clips", sum(r["seconds"] for r in out) / 3600, "hours")
    pq.write_table(pa.Table.from_pylist(out), args.output)
