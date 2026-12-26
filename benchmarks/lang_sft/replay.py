"""Replay recordings through live transcription settings on a GPU.

Every recording gets its own streaming processor, fed one second at a time,
and the buffers of all of them are decoded together. This compares ways of
committing words on many recordings, without waiting for their real length.
"""
import argparse
import glob
import io
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, BrokenBarrierError

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

import local_agreement
from audio import RATE, Room, decode
from scoring import score
from segment import Timer
from train_asr import clean_text
from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor
from whisperlivekit.timed_objects import ASRToken

CONDITIONS = {"clean": None, "room": (12, 20), "bad_room": (3, 8)}


class SharedDecoder:
    """Decodes the buffers of all streams in one batch."""
    sep, tokenizer, confidence_validation = " ", None, False
    buffer_trimming, buffer_trimming_sec = "segment", 15

    def __init__(self, timer, streams):
        self.timer, self.waiting = timer, []
        self.barrier = Barrier(streams, action=self.decode)
        self.done = {}

    def decode(self):
        streams, audios = zip(*self.waiting) if self.waiting else ((), ())
        self.waiting = []
        self.done = dict(zip(streams, self.timer(audios))) if audios else {}

    def turn(self, stream, audio=None):
        """Wait for the other streams, return the words of this one."""
        if audio is not None:
            self.waiting.append((stream, audio))
        self.barrier.wait()
        return self.done.get(stream)


class Stream:
    """The speech recognizer as one streaming processor sees it."""

    def __init__(self, decoder, name):
        self.decoder, self.name, self.used = decoder, name, False

    def __getattr__(self, name):
        return getattr(self.decoder, name)

    def transcribe(self, audio, init_prompt=None):
        self.used = True
        if len(audio) <= RATE:
            return self.decoder.turn(self.name) or []
        return self.decoder.turn(self.name, audio) or []

    def ts_words(self, words):
        ends = [start for _, start in words[1:]]
        ends += [start + 0.4 for _, start in words[-1:]]
        return [ASRToken(start, end, text)
                for (text, start), end in zip(words, ends)]

    def segments_end_ts(self, words):
        return [words[-1][1]] if words else []


def run(processor, decoder, name, audio, turns):
    """Feed one recording in steps, returning the committed text."""
    stream = Stream(decoder, name)
    online, texts = processor(stream), []
    for turn in range(turns):
        chunk = audio[turn * RATE:(turn + 1) * RATE]
        stream.used = False
        if len(chunk):
            online.insert_audio_chunk(chunk)
            texts += online.process_iter()[0]
        elif turn == turns - 1:
            texts += online.finish()[0]
        if not stream.used:
            decoder.turn(name)
    return " ".join(token.text for token in texts)


def recordings(pattern, field, count, shortest):
    """Return long recordings of a test set with their transcripts."""
    rows = [r for path in sorted(glob.glob(pattern)) for r in pq.read_table(
        path, columns=["audio", field]).to_pylist()]
    rows = [r for r in rows if r[field] and "[?]" not in r[field] and
            shortest < sf.info(io.BytesIO(
                r["audio"]["bytes"])).duration < 120]
    np.random.default_rng(0).shuffle(rows)
    return [(decode(r["audio"]["bytes"]), clean_text(r[field]))
            for r in rows[:count]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--text-field", default="transcript")
    parser.add_argument("--rooms", required=True)
    parser.add_argument("--clips", type=int, default=30)
    parser.add_argument("--shortest", type=float, default=40)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--settings", nargs="+", default=["3,8,24"],
                        help="Lookahead, context and buffer seconds")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    timer, room = Timer(args.model, args.language), Room(args.rooms)
    clips = recordings(args.data, args.text_field, args.clips, args.shortest)
    names, audios, texts = [], [], []
    for condition in args.conditions:
        for i, (audio, text) in enumerate(clips):
            if CONDITIONS[condition]:
                audio = room(audio, np.random.default_rng(i),
                             snr=CONDITIONS[condition])
            names.append((condition, i))
            audios.append(audio)
            texts.append(text)
    print(len(clips), "recordings", flush=True)
    results = {"whole": [" ".join(w for w, _ in words)
                         for words in timer(audios)]}
    turns = max(len(a) for a in audios) // RATE + 2
    for setting in ["original", *args.settings]:
        processor = OnlineASRProcessor
        if setting != "original":
            processor = local_agreement.ContextASRProcessor
            (local_agreement.LOOKAHEAD, local_agreement.CONTEXT,
             local_agreement.MAX_BUFFER) = map(float, setting.split(","))
        decoder = SharedDecoder(timer, len(audios))
        with ThreadPoolExecutor(len(audios)) as pool:
            jobs = [pool.submit(run, processor, decoder, i, audio, turns)
                    for i, audio in enumerate(audios)]
            for job in jobs:
                job.add_done_callback(
                    lambda j: j.exception() and decoder.barrier.abort())
        errors = [j.exception() for j in jobs if j.exception() and
                  not isinstance(j.exception(), BrokenBarrierError)]
        if errors:
            raise errors[0]
        results[setting] = [job.result() for job in jobs]
    for setting, heard in results.items():
        for condition in args.conditions:
            rates = score([(t, h) for (c, _), t, h in zip(
                names, texts, heard) if c == condition])
            print(setting, condition, " ".join(
                f"{k} {v:.3f}" for k, v in rates.items()), flush=True)
    with open(args.output, "w") as out:
        json.dump({"names": names, "references": texts, **results}, out,
                  ensure_ascii=False, indent=1)
