"""Cut recordings over 30 seconds into transcribed training clips.

A speech model times the words, which are matched to those of the
transcript. Recordings are cut in quiet moments between two matched words,
wherever they fall in a sentence, as live transcription does.
"""
import argparse
import glob
import io

import numba
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from rapidfuzz.distance import Levenshtein
from transformers import (GenerationConfig, WhisperForConditionalGeneration,
                          WhisperProcessor)
from transformers.models.whisper import generation_whisper

from audio import RATE, decode
from scoring import normalize
from train_asr import clean_text

WINDOW = 30 * RATE
UNCLEAR = "\u00a7"
SHORTEST, LONGEST = 3, 28

warp = numba.njit(generation_whisper._dynamic_time_warping)


class Timer:
    """Transcribe recordings with a start time for each word."""

    def __init__(self, path, token):
        base = "openai/whisper-large-v3-turbo"
        self.processor = WhisperProcessor.from_pretrained(base)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        # Only the second returns the attention that words are timed with
        self.model, self.attentive = [
            WhisperForConditionalGeneration.from_pretrained(
                path, dtype=self.dtype, attn_implementation=kind
            ).to(self.device).eval() for kind in ("sdpa", "eager")]
        config = GenerationConfig.from_pretrained(base)
        config.forced_decoder_ids = None
        self.model.generation_config = config
        self.heads = config.alignment_heads
        self.prompt = self.processor.tokenizer.convert_tokens_to_ids(
            ["<|startoftranscript|>", f"<|{token}|>", "<|transcribe|>",
             "<|notimestamps|>"])
        self.token = token

    def __call__(self, audios):
        """Return the timed words of each recording."""
        windows = [(i, start) for i, audio in enumerate(audios)
                   for start in range(0, len(audio) - RATE, WINDOW)]
        words = [[] for _ in audios]
        for at in range(0, len(windows), 64):
            batch = windows[at:at + 64]
            clips = [audios[i][s:s + WINDOW] for i, s in batch]
            for (i, start), timed in zip(batch, self.decode(clips)):
                words[i] += [(w, t + start / RATE) for w, t in timed]
        return words

    @torch.inference_mode()
    def decode(self, clips):
        """Return the timed words of clips of at most 30 seconds."""
        features = self.processor(
            clips, sampling_rate=RATE, return_tensors="pt"
        ).input_features.to(self.device, self.dtype)
        end = self.processor.tokenizer.eos_token_id
        texts = [[t for t in ids if t < end] for ids in self.model.generate(
            features, language=self.token, task="transcribe",
            max_new_tokens=400).tolist()]
        width = max(map(len, texts))
        # The attention maps of the encoder would fill the GPU
        heard = self.model.get_encoder()(features).last_hidden_state
        output = self.attentive(
            encoder_outputs=(heard,), decoder_input_ids=torch.tensor(
                [self.prompt + t + [end] * (width - len(t)) for t in texts],
                device=self.device), output_attentions=True, use_cache=False)
        attention = torch.stack([output.cross_attentions[layer][:, head]
                                 for layer, head in self.heads], 1).float()
        # The attention at each token is for the one that follows it
        first = len(self.prompt) - 1
        return [self.words(ids, self.times(
            a[:, first:first + len(ids) + 1, :len(clip) // 320]))
            for ids, a, clip in zip(texts, attention, clips)]

    def times(self, attention):
        """Return when each token starts, in seconds."""
        attention = (attention - attention.mean(-2, keepdim=True)) / \
            attention.std(-2, keepdim=True, unbiased=False)
        attention = generation_whisper._median_filter(attention, 7)
        tokens, frames = warp(-attention.mean(0).cpu().double().numpy())
        starts = np.diff(tokens, prepend=-1) > 0
        return (frames[starts] * 0.02).tolist()

    def words(self, ids, times):
        tokenizer, groups = self.processor.tokenizer, []
        for token, time in zip(ids, times):
            piece = tokenizer.convert_ids_to_tokens(token)
            if piece.startswith("Ġ") or not groups:
                groups.append(([], time))
            groups[-1][0].append(token)
        return [(tokenizer.decode(tokens).strip(), time)
                for tokens, time in groups]


def quietest(audio, time):
    """Return the quietest moment near a time and its level."""
    frame = RATE // 20
    start = max(int((time - 0.25) * RATE), 0)
    near = audio[start:start + 10 * frame]
    near = near[:len(near) // frame * frame].reshape(-1, frame)
    levels = (near ** 2).mean(axis=1)
    best = int(levels.argmin())
    return (start + (best + 0.5) * frame) / RATE, levels[best]


def segments(audio, text, timed, rng):
    """Return (start, end, text) of clips cut from one recording."""
    text = clean_text(text.replace("[?]", f" {UNCLEAR} "))
    words = text.split()
    truth = [UNCLEAR if w == UNCLEAR else normalize(w) for w in words]
    heard = [normalize(w) for w, _ in timed]
    starts = {}
    for op in Levenshtein.opcodes(truth, heard):
        if op.tag == "equal":
            for i in range(op.src_end - op.src_start):
                starts[op.src_start + i] = timed[op.dest_start + i][1]
    cuts = [(0.0, 0, 0)] + [
        (*quietest(audio, starts[i]), i) for i in sorted(starts)
        if i and i - 1 in starts] + [(len(audio) / RATE, 0, len(words))]
    clips, at = [], 0
    while at < len(cuts) - 1:
        begin, _, first = cuts[at]
        options = [j for j in range(at + 1, len(cuts))
                   if SHORTEST <= cuts[j][0] - begin <= LONGEST]
        if not options:
            at += 1
            continue
        target = begin + rng.uniform(SHORTEST, LONGEST)
        near = [j for j in options if abs(cuts[j][0] - target) < 3] or options
        at = min(near, key=lambda j: cuts[j][1])
        end, _, last = cuts[at]
        known = sum(i in starts for i in range(first, last))
        if last > first and known >= 0.7 * (last - first) and \
                UNCLEAR not in words[first:last]:
            clips.append((begin, end, " ".join(words[first:last])))
    return clips


def encoded(audio):
    buffer = io.BytesIO()
    sf.write(buffer, audio, RATE, format="FLAC")
    return {"bytes": buffer.getvalue(), "path": None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--text-field", default="transcript")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1,
                        help="Processes that share the files")
    parser.add_argument("--output", required=True, help="Folder to write to")
    args = parser.parse_args()
    timer, rng = Timer(args.model, args.language), np.random.default_rng(0)
    total = kept = 0
    for n, path in enumerate(sorted(glob.glob(args.data))):
        if n % args.parts != args.part:
            continue
        rows = []
        for batch in pq.ParquetFile(path).iter_batches(
                64, columns=["audio", args.text_field]):
            clips = [(r["audio"]["bytes"], r[args.text_field])
                     for r in batch.to_pylist() if r[args.text_field]]
            clips = [(decode(a), t) for a, t in clips
                     if sf.info(io.BytesIO(a)).duration > 30]
            for (audio, text), timed in zip(
                    clips, timer([a for a, _ in clips]) if clips else []):
                total += len(audio) / RATE / 3600
                for start, end, words in segments(audio, text, timed, rng):
                    kept += (end - start) / 3600
                    rows.append({"audio": encoded(
                        audio[int(start * RATE):int(end * RATE)]),
                        args.text_field: words})
        pq.write_table(pa.Table.from_pylist(rows),
                       f"{args.output}/train-{n:05}.parquet")
        print(path, "%.1f of %.1f hours kept" % (kept, total), flush=True)
