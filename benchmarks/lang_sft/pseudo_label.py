"""Transcribe untranscribed speech with two models, keep where they agree."""
import argparse
import glob
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from rapidfuzz.distance import Levenshtein
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from audio import RATE, decode
from scoring import normalize


class Clips(Dataset):
    def __init__(self, encoded, processor):
        self.encoded, self.processor = encoded, processor

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, i):
        return self.processor(
            decode(self.encoded[i])[:30 * RATE], sampling_rate=RATE,
            return_tensors="pt").input_features[0].half()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs=2, required=True,
                        help="The text of the first is kept")
    parser.add_argument("--language", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--difference", type=float, default=0.15,
                        help="Largest share of letters that may differ")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", required=True, help="Folder")
    args = parser.parse_args()
    processor = WhisperProcessor.from_pretrained(
        "openai/whisper-large-v3-turbo")
    models = [WhisperForConditionalGeneration.from_pretrained(
        name, dtype=torch.float16).cuda().eval() for name in args.models]
    Path(args.output).mkdir(parents=True, exist_ok=True)
    for path in sorted(glob.glob(args.data)):
        output = Path(args.output) / Path(path).name
        if output.exists():
            continue
        audio = pq.read_table(path, columns=["audio"])["audio"].to_pylist()
        texts = [[], []]
        for features in DataLoader(Clips([a["bytes"] for a in audio],
                                         processor), 64,
                                   num_workers=args.workers):
            for model, out in zip(models, texts):
                with torch.inference_mode():
                    ids = model.generate(
                        features.cuda(), language=args.language,
                        task="transcribe", max_new_tokens=300)
                out += processor.batch_decode(ids, skip_special_tokens=True)
        rows = []
        for clip, text, other in zip(audio, *texts):
            a, b = (normalize(t).replace(" ", "") for t in (text, other))
            if len(text.split()) > 3 and Levenshtein.distance(a, b) <= \
                    args.difference * max(len(a), len(b)):
                rows.append({"audio": clip, "transcription": text.strip()})
        pq.write_table(pa.Table.from_pylist(rows), output)
        print(path, len(rows), "of", len(audio), flush=True)
