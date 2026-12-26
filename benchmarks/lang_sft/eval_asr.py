"""Score Whisper checkpoints on clean clips and on simulated rooms."""
import argparse
import json

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from audio import RATE, Room, decode
from scoring import normalize
from train_asr import clean_text, load


def errors(reference, hypothesis):
    """Return the edit distance of two sequences."""
    row = np.arange(len(hypothesis) + 1)
    for i, r in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, h in enumerate(hypothesis, 1):
            previous, row[j] = row[j], min(
                row[j] + 1, row[j - 1] + 1, previous + (r != h))
    return row[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--text-field", default="transcription")
    parser.add_argument("--language", required=True)
    parser.add_argument("--rooms", required=True)
    parser.add_argument("--clips", type=int, default=200)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data = load(args.data, args.text_field).shuffle(seed=0)
    clips = [(decode(row["audio"]["bytes"]),
              normalize(clean_text(row["text"])))
             for row in data.select(range(min(args.clips, len(data))))]
    room, rng = Room(args.rooms), np.random.default_rng(1)
    conditions = {"clean": [a for a, _ in clips],
                  "room": [room(a, rng, snr=(12, 20)) for a, _ in clips],
                  "bad_room": [room(a, rng, snr=(3, 8)) for a, _ in clips]}
    processor = WhisperProcessor.from_pretrained(
        "openai/whisper-large-v3-turbo")
    results = []
    for name in args.models:
        model = WhisperForConditionalGeneration.from_pretrained(
            name, dtype=torch.float16).cuda().eval()
        model.generation_config.forced_decoder_ids = None
        for condition, audios in conditions.items():
            texts = []
            for i in range(0, len(audios), 32):
                features = processor(
                    audios[i:i + 32], sampling_rate=RATE,
                    return_tensors="pt").input_features.cuda().half()
                with torch.inference_mode():
                    ids = model.generate(
                        features, language=args.language, task="transcribe",
                        max_new_tokens=400)
                texts += processor.batch_decode(ids, skip_special_tokens=True)
            texts = [normalize(t) for t in texts]
            words = sum(errors(r.split(), t.split())
                        for (_, r), t in zip(clips, texts))
            letters = sum(errors(r, t) for (_, r), t in zip(clips, texts))
            results.append({
                "model": name, "condition": condition,
                "wer": words / sum(len(r.split()) for _, r in clips),
                "cer": letters / sum(len(r) for _, r in clips),
                "texts": texts})
            print(name, condition, "WER %.3f CER %.3f" % (
                results[-1]["wer"], results[-1]["cer"]), flush=True)
    with open(args.output, "w") as out:
        json.dump({"references": [r for _, r in clips],
                   "results": results}, out, ensure_ascii=False, indent=1)
