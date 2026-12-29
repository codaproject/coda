"""Fine-tune Whisper to write interviews in English straight from speech.

Learns from the transcribed clips whose translations by several models agree.
Transcribes a share of the batches, to keep learning what the words are.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import torch
from datasets import Audio, concatenate_datasets, load_dataset
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)

from audio import Room, decode
from mt_sources import SOURCES
from train_asr import Collator, clean_text, get_prefix, usable
from train_mt import consensus, read

# Tokens of the closest languages that Whisper has
TOKENS = {"ts": "sw", "zu": "sn", "st": "ln", "tw": "yo"}


class SpeechTranslationCollator(Collator):
    """Mix clips of one language into windows that share a task."""

    def __init__(self, processor, transcribe, *args):
        super().__init__(processor, None, *args)
        self.transcribe = transcribe

    def __call__(self, rows):
        rng = np.random.default_rng(torch.randint(2 ** 31, (1,)).item())
        windows = []
        for lang in sorted({r["lang"] for r in rows}):
            same = [r for r in rows if r["lang"] == lang]
            write = rng.random() < self.transcribe
            clips = [(decode(r["audio"]["bytes"]), clean_text(r["text"])
                      if write else r["english"]) for r in same]
            prefix = get_prefix(self.processor, TOKENS[lang],
                                "transcribe" if write else "translate")
            windows += [(audio, prefix, text)
                        for audio, text in self.mix(clips, rng)]
        return self.features(windows)


def load(data, teachers, agreement):
    """Return the clips with a translation most of the teachers agree on."""
    english = {}
    for same in zip(*map(read, teachers), strict=True):
        best = consensus([r["translation"] for r in same])
        if best["agreement"] >= agreement and \
                "[unclear]" not in best["english"]:
            english[same[0]["lang"], same[0]["id"]] = best["english"]
    parts = []
    for lang, (pattern, field) in SOURCES.items():
        for path in sorted(glob.glob(f"{data}/{pattern}")):
            part = load_dataset("parquet", data_files=path, split="train")
            keys = [(lang, f"{Path(path).name}:{i}")
                    for i in range(len(part))]
            rows = [i for i, key in enumerate(keys) if key in english]
            parts.append(
                part.select_columns(["audio", field]).select(rows)
                .rename_column(field, "text")
                .cast_column("audio", Audio(decode=False))
                .add_column("lang", [lang] * len(rows))
                .add_column("english", [english[keys[i]] for i in rows]))
            print(path, len(rows), "clips", flush=True)
    return concatenate_datasets(parts).filter(usable, num_proc=8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai/whisper-large-v3")
    parser.add_argument("--data", required=True)
    parser.add_argument("--teachers", nargs="+", required=True)
    parser.add_argument("--agreement", type=float, default=35)
    parser.add_argument("--rooms", required=True)
    parser.add_argument("--transcribe", type=float, default=0.3)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa")
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05
    data = load(args.data, args.teachers, args.agreement)
    print(len(data), "clips", flush=True)
    # A batch of 16 needs a GPU with more than 100 GB
    memory = torch.cuda.get_device_properties(0).total_memory
    split = 1 if memory > 1e11 else 2
    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=args.output, num_train_epochs=args.epochs,
            max_steps=args.max_steps, learning_rate=args.lr,
            per_device_train_batch_size=args.batch // split,
            gradient_accumulation_steps=2 * split, warmup_steps=300,
            lr_scheduler_type="cosine", weight_decay=0.01, bf16=True,
            tf32=True, optim="adamw_torch_fused", logging_steps=25,
            save_steps=1000, save_total_limit=1, report_to=[],
            dataloader_num_workers=args.workers,
            remove_unused_columns=False),
        data_collator=SpeechTranslationCollator(
            processor, args.transcribe, Room(args.rooms), 0.3, 0.3, 0.04),
        train_dataset=data)
    trainer.train()
    model.half().save_pretrained(args.output)
    processor.save_pretrained(args.output)
