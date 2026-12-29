"""Translate or transcribe pieces of speech with a Whisper checkpoint."""
import argparse
import json

import pyarrow.parquet as pq
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from audio import RATE, decode
from train_st import TOKENS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", default="translate",
                        choices=["translate", "transcribe"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps"
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float16).to(device).eval()
    model.generation_config.forced_decoder_ids = None
    rows = pq.read_table(args.input).to_pylist()
    with open(args.output, "w") as out:
        for lang in TOKENS:
            same = [r for r in rows if r["lang"] == lang]
            for at in range(0, len(same), 16):
                batch = same[at:at + 16]
                features = processor(
                    [decode(r.pop("audio")) for r in batch],
                    sampling_rate=RATE, return_tensors="pt").input_features
                with torch.inference_mode():
                    ids = model.generate(
                        features.to(device, torch.float16),
                        language=TOKENS[lang], task=args.task, num_beams=4,
                        no_repeat_ngram_size=4, max_new_tokens=300)
                texts = processor.batch_decode(ids, skip_special_tokens=True)
                for row, text in zip(batch, texts):
                    out.write(json.dumps({**row, "translation": text.strip()},
                                         ensure_ascii=False) + "\n")
