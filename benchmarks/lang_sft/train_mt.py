"""Fine-tune a translation model on speech transcripts and their errors.

English targets are the teacher translation that agrees best with those of
the other teachers. Sources are the transcript as written, without case and
punctuation, or as misrecognized by the speech model. Written interviews were
never spoken, so they get the word errors the speech model made elsewhere.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from datasets import Dataset
from rapidfuzz.distance import Levenshtein
from sacrebleu import sentence_chrf
from torch.nn.utils.rnn import pad_sequence
from transformers import (AutoModelForCausalLM, AutoModelForSeq2SeqLM,
                          AutoTokenizer, Trainer, TrainingArguments)

from mt_inputs import strip
from translate import NAMES, NLLB, PLAIN


def read(path):
    return [json.loads(line) for line in open(path)]


def consensus(candidates):
    """Return the candidate closest to the others and its mean chrF."""
    scores = [sum(sentence_chrf(c, [o]).score for j, o in
                  enumerate(candidates) if j != i) / (len(candidates) - 1)
              for i, c in enumerate(candidates)]
    best = max(range(len(candidates)), key=scores.__getitem__)
    return {"english": candidates[best], "agreement": scores[best]}


def speech_examples(teachers, hypotheses, agreement):
    """Return source variants of each transcript with its translation."""
    rows = [read(path) for path in teachers]
    spoken = {(h["lang"], h["id"]): h["hypothesis"]
              for path in hypotheses for h in read(path)}
    data = Dataset.from_list([
        {"lang": same[0]["lang"], "id": same[0]["id"],
         "source": same[0]["source"],
         "candidates": [r["translation"] for r in same]}
        for same in zip(*rows, strict=True)])
    data = data.map(consensus, input_columns="candidates", num_proc=8)
    print("mean agreement", sum(data["agreement"]) / len(data), flush=True)
    for row in data:
        if row["agreement"] < agreement or "[unclear]" in row["english"]:
            continue
        sources = [row["source"], strip(row["source"])]
        heard = spoken.get((row["lang"], row["id"]))
        if heard:
            sources = [random.choice(sources), heard, strip(heard)]
        for source in sources:
            yield {"lang": row["lang"], "source": source,
                   "english": row["english"]}


def word_errors(hypotheses, transcripts):
    """Return what each word was heard as, by language, once per time."""
    said = {(r["lang"], r["id"]): r["source"] for r in read(transcripts)}
    heard = defaultdict(lambda: defaultdict(list))
    for row in (h for path in hypotheses for h in read(path)):
        true = strip(said[row["lang"], row["id"]]).split()
        words = strip(row["hypothesis"]).split()
        for op in Levenshtein.opcodes(true, words):
            size = op.src_end - op.src_start
            if op.tag == "delete" or size == op.dest_end - op.dest_start:
                for i in range(size):
                    heard[row["lang"]][true[op.src_start + i]].append(
                        "" if op.tag == "delete" else words[op.dest_start + i])
    return heard


def interviews(path, agreement, test=False):
    """Return the written interviews to train on, or the one in 60 to test."""
    return [row for row in read(path) if row["agreement"] >= agreement and
            (int(row["id"].split("-")[1]) % 60 == 0) == test]


def mishear(text, heard):
    """Return a text with the word errors of the speech model."""
    words = [random.choice(heard.get(w) or [w]) for w in strip(text).split()]
    return " ".join(" ".join(words).split())


def interview_examples(rows, heard):
    """Return written interviews as they are, stripped and misheard."""
    for row in rows:
        for source in (row["source"], strip(row["source"]),
                       mishear(row["source"], heard[row["lang"]])):
            yield {"lang": row["lang"], "source": source,
                   "english": row["english"]}


def gold_examples(paths):
    """Return professionally translated SMOL documents and sentences."""
    for path in paths:
        for row in read(path):
            lang = {"ak": "tw"}.get(row["tl"], row["tl"])
            pairs = [(row["trg"], row["src"])] if "trg" in row else \
                list(zip(row["trgs"], row["srcs"]))
            for i in range(0, len(pairs), 3):
                source = " ".join(p[0] for p in pairs[i:i + 3])
                english = " ".join(p[1] for p in pairs[i:i + 3])
                for text in (source, strip(source)):
                    yield {"lang": lang, "source": text, "english": english}


class Encoder:
    """Turn examples into padded batches for either model family."""

    def __init__(self, name, seq2seq):
        self.seq2seq = seq2seq
        self.tokenizer = AutoTokenizer.from_pretrained(name)

    def encode(self, row):
        tokenizer = self.tokenizer
        if self.seq2seq:
            tokenizer.src_lang = NLLB[row["lang"]]
            tokenizer.tgt_lang = "eng_Latn"
            return tokenizer(row["source"], text_target=row["english"],
                             max_length=400, truncation=True)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": PLAIN.format(
                name=NAMES[row["lang"]], text=row["source"])}],
            add_generation_prompt=True, enable_thinking=False,
            tokenize=False)
        prompt = tokenizer(prompt, add_special_tokens=False).input_ids
        reply = tokenizer(row["english"] + "<|im_end|>",
                          add_special_tokens=False).input_ids
        return {"input_ids": prompt + reply,
                "attention_mask": [1] * (len(prompt) + len(reply)),
                "labels": [-100] * len(prompt) + reply}

    def collate(self, rows):
        fill = {"input_ids": self.tokenizer.pad_token_id,
                "attention_mask": 0, "labels": -100}
        return {key: pad_sequence([torch.tensor(r[key]) for r in rows],
                                  batch_first=True, padding_value=value)
                for key, value in fill.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--teachers", nargs="+", required=True)
    parser.add_argument("--hypotheses", nargs="+", default=[])
    parser.add_argument("--gold", nargs="+", default=[])
    parser.add_argument("--interviews")
    parser.add_argument("--agreement", type=float, default=45)
    parser.add_argument("--interview-agreement", type=float, default=55)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch", type=int, default=32)
    # NLLB-3.3B runs out of memory on 80 GB with a split of 4
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    random.seed(0)
    seq2seq = "nllb" in args.model
    encoder = Encoder(args.model, seq2seq)
    examples = [*speech_examples(args.teachers, args.hypotheses,
                                 args.agreement),
                *gold_examples(args.gold)]
    if args.interviews:
        heard = word_errors(args.hypotheses, args.teachers[0])
        examples += interview_examples(
            interviews(args.interviews, args.interview_agreement), heard)
    print(len(examples), "examples", flush=True)
    data = Dataset.from_list(examples).map(
        encoder.encode, remove_columns=["lang", "source", "english"],
        num_proc=8)
    data = data.filter(lambda ids: len(ids) <= 1024,
                       input_columns="input_ids", num_proc=8)
    family = AutoModelForSeq2SeqLM if seq2seq else AutoModelForCausalLM
    model = family.from_pretrained(args.model, dtype=torch.float32)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output, num_train_epochs=args.epochs,
            max_steps=args.max_steps, learning_rate=args.lr,
            per_device_train_batch_size=args.batch // args.split,
            gradient_accumulation_steps=args.split, warmup_steps=200,
            lr_scheduler_type="cosine", weight_decay=0.01, bf16=True,
            optim="adamw_torch_fused", logging_steps=50, save_steps=2000,
            save_total_limit=1, report_to=[],
            train_sampling_strategy="group_by_length",
            gradient_checkpointing=not seq2seq, dataloader_num_workers=4),
        data_collator=encoder.collate, train_dataset=data)
    checkpoint = None
    if args.resume:
        # The trainer state is written last, so its checkpoint is complete
        checkpoint = str(max(Path(args.output).glob(
            "checkpoint-*/trainer_state.json"),
            key=lambda path: path.stat().st_mtime).parent)
    trainer.train(resume_from_checkpoint=checkpoint)
    if trainer.is_world_process_zero():
        model.to(torch.bfloat16).save_pretrained(args.output)
        encoder.tokenizer.save_pretrained(args.output)
