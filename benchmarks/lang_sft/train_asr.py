"""Fine-tune Whisper on transcribed speech with simulated room acoustics."""
import argparse
import glob
import io
import re

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, concatenate_datasets, load_dataset
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)

from audio import RATE, Room, decode

MAX_SAMPLES = 30 * RATE
# Tokens before the text
PREFIX = 4


class Collator:
    """Decode, augment and featurize a batch.

    Short neighbors are joined up to 30 seconds, so a window holds several
    turns with pauses, as in an interview. Some windows are only noise, with
    nothing to transcribe.
    """

    def __init__(self, processor, prefix, room, clean, join, empty):
        self.processor, self.prefix, self.room = processor, prefix, room
        self.clean, self.join, self.empty = clean, join, empty

    def silence(self, rng):
        """Return a pause, usually short."""
        longest = 1 if rng.random() < 0.8 else 8
        return np.zeros(int(rng.uniform(0.2, longest) * RATE), np.float32)

    def mix(self, clips, rng):
        """Return windows of (audio, text) from clips, joined and augmented."""
        joined = []
        for audio, text in clips:
            pause = self.silence(rng)
            if joined and rng.random() < self.join and len(joined[-1][0]) + \
                    len(pause) + len(audio) < MAX_SAMPLES:
                joined[-1] = (np.concatenate([joined[-1][0], pause, audio]),
                              f"{joined[-1][1]} {text}")
            else:
                if 2 * len(pause) + len(audio) < MAX_SAMPLES and \
                        rng.random() < 0.2:
                    audio = np.concatenate([pause, audio, pause])
                joined.append((audio[:MAX_SAMPLES], text))
        windows = []
        for audio, text in joined:
            if rng.random() > self.clean:
                voice = clips[rng.integers(len(clips))][0] \
                    if rng.random() < 0.2 else None
                audio = self.room(audio, rng, voice)
            if rng.random() < self.empty:
                audio, text = self.room.noise(len(audio), rng), ""
            windows.append((audio, text))
        return windows

    def features(self, windows):
        """Return model inputs for windows of (audio, prefix, text)."""
        labels = [prefix + self.processor.tokenizer(
            text, add_special_tokens=False).input_ids[:440] +
            [self.processor.tokenizer.eos_token_id]
            for _, prefix, text in windows]
        features = self.processor.feature_extractor(
            [audio for audio, _, _ in windows], sampling_rate=RATE,
            return_tensors="pt", return_attention_mask=False).input_features
        width = max(map(len, labels))
        labels = torch.tensor([x + [-100] * (width - len(x))
                               for x in labels])
        decoder = labels[:, :-1].masked_fill(
            labels[:, :-1] == -100, self.processor.tokenizer.eos_token_id)
        targets = labels[:, 1:].clone()
        # The language and task tokens are given at inference
        targets[:, :PREFIX - 1] = -100
        return {"input_features": features, "decoder_input_ids": decoder,
                "labels": targets}

    def __call__(self, rows):
        rng = np.random.default_rng(torch.randint(2 ** 31, (1,)).item())
        clips = [(decode(r["audio"]["bytes"]), clean_text(r["text"]))
                 for r in rows]
        return self.features([(audio, self.prefix, text)
                              for audio, text in self.mix(clips, rng)])


def get_prefix(processor, language, task="transcribe"):
    """Return the tokens that start a decode."""
    return processor.tokenizer.convert_tokens_to_ids(
        ["<|startoftranscript|>", f"<|{language}|>", f"<|{task}|>",
         "<|notimestamps|>"])


def clean_text(text):
    """Drop transcriber marks such as [pause] and spelled-out underscores."""
    return " ".join(re.sub(r"\[[^\]]*\]", " ", text or "")
                    .replace("_", "").split())


def usable(row):
    """Return whether a clip is fully transcribed and fits one window."""
    return "[?]" not in (row["text"] or "") and \
        bool(clean_text(row["text"])) and \
        sf.info(io.BytesIO(row["audio"]["bytes"])).duration <= 30


def load(patterns, text_field):
    parts = [load_dataset("parquet", data_files=sorted(glob.glob(p)),
                          split="train") for p in patterns]
    names = {"audio": ["audio", "audio_path"],
             "text": [text_field, "transcript", "transcription", "text"]}
    for i, part in enumerate(parts):
        columns = {name: next(c for c in options if c in part.column_names)
                   for name, options in names.items()}
        part = part.select_columns(list(columns.values()))
        for name, column in columns.items():
            if column != name:
                part = part.rename_column(column, name)
        parts[i] = part.cast_column("audio", Audio(decode=False))
    data = concatenate_datasets(parts)
    return data.filter(usable, num_proc=min(16, len(data)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--text-field", default="transcription")
    parser.add_argument("--language", required=True,
                        help="Whisper language token to train with")
    parser.add_argument("--rooms", required=True)
    parser.add_argument("--clean", type=float, default=0.3)
    parser.add_argument("--join", type=float, default=0.3)
    parser.add_argument("--empty", type=float, default=0.04)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    processor = WhisperProcessor.from_pretrained(
        "openai/whisper-large-v3-turbo")
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa")
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05
    data = load(args.train, args.text_field)
    print(len(data), "clips", flush=True)
    # A batch of 32 takes about 80 GB
    memory = torch.cuda.get_device_properties(0).total_memory
    split = 1 if memory > 1e11 else 2
    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=args.output, num_train_epochs=args.epochs,
            max_steps=args.max_steps, learning_rate=args.lr,
            per_device_train_batch_size=args.batch // split,
            gradient_accumulation_steps=split, warmup_steps=200,
            lr_scheduler_type="cosine", weight_decay=0.01, bf16=True,
            tf32=True, optim="adamw_torch_fused", logging_steps=25,
            save_steps=1000, save_total_limit=1, report_to=[],
            dataloader_num_workers=args.workers,
            remove_unused_columns=False),
        data_collator=Collator(processor, get_prefix(processor, args.language),
                               Room(args.rooms), args.clean, args.join,
                               args.empty),
        train_dataset=data)
    trainer.train()
    model.half().save_pretrained(args.output)
    processor.save_pretrained(args.output)
