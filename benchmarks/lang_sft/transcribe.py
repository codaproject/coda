"""Transcribe training speech in simulated rooms to get realistic errors.

The output pairs each transcript in the translation sources with what the
speech model makes of its audio.
"""
import argparse
import io
import json

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from audio import RATE, Room, decode
from mt_sources import SOURCES

WINDOW = 30 * RATE


class Clips(Dataset):
    """Featurized 30-second windows of the clips to transcribe."""

    def __init__(self, data, lang, wanted, rooms, processor):
        self.room, self.processor = Room(rooms), processor
        self.folder = f"{data}/{SOURCES[lang][0].rsplit('/', 1)[0]}"
        self.windows, self.audio = [], {}
        by_file = {}
        for name in wanted:
            path, index = name.rsplit(":", 1)
            by_file.setdefault(path, []).append(int(index))
        for path, rows in by_file.items():
            column = pq.read_table(f"{self.folder}/{path}",
                                   columns=["audio"])["audio"]
            for i in rows:
                encoded = column[i].as_py()["bytes"]
                name = f"{path}:{i}"
                self.audio[name] = encoded
                length = sf.info(io.BytesIO(encoded)).duration * RATE
                # A last window under a second has no usable speech
                self.windows += [(name, start) for start in range(
                    0, max(int(length) - RATE, 1), WINDOW)]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        name, start = self.windows[i]
        rng = np.random.default_rng(i)
        audio = decode(self.audio[name])[start:start + WINDOW]
        if rng.random() < 0.7:
            audio = self.room(audio, rng, snr=(3, 20))
        return name, start, self.processor(
            audio, sampling_rate=RATE,
            return_tensors="pt").input_features[0].half()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lang", required=True, choices=SOURCES)
    parser.add_argument("--token", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--rooms", required=True)
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.sources)]
    wanted = [r["id"] for r in rows if r["lang"] == args.lang]
    np.random.default_rng(0).shuffle(wanted)
    processor = WhisperProcessor.from_pretrained(
        "openai/whisper-large-v3-turbo")
    clips = Clips(args.data, args.lang, wanted[:args.limit], args.rooms,
                  processor)
    print(len(clips), "windows", flush=True)
    device = "cuda" if torch.cuda.is_available() else "mps"
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float16).to(device).eval()
    model.generation_config.forced_decoder_ids = None
    texts = {}
    for n, (names, starts, features) in enumerate(
            DataLoader(clips, 64, num_workers=20)):
        with torch.inference_mode():
            ids = model.generate(features.to(device), language=args.token,
                                 task="transcribe", max_new_tokens=400)
        for name, start, text in zip(names, starts.tolist(),
                                     processor.batch_decode(
                                         ids, skip_special_tokens=True)):
            texts.setdefault(name, {})[start] = text.strip()
        if n % 50 == 0:
            print(n * 64, flush=True)
    with open(args.output, "w") as out:
        for name, parts in texts.items():
            text = " ".join(parts[s] for s in sorted(parts))
            out.write(json.dumps({"lang": args.lang, "id": name,
                                  "hypothesis": text},
                                 ensure_ascii=False) + "\n")
