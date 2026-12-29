"""Score MLX Whisper checkpoints on our narratives, clean and in rooms."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx_whisper
import numpy as np

from audio import RATE, Room, decode
from eval_asr import errors, normalize

sys.path.insert(0, str(Path(__file__).parents[1] / "lang_support"))
from dataset_io import load_samples  # noqa: E402

CONDITIONS = {"clean": None, "room": (12, 20), "bad_room": (3, 8)}


def read_audio(path):
    with tempfile.TemporaryDirectory() as folder:
        wav = f"{folder}/clip.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path),
                        "-ac", "1", "-ar", str(RATE), wav], check=True)
        return decode(wav)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--rooms", default=os.path.expanduser(
        "~/.data/coda_lang/rooms"))
    parser.add_argument("--clips", type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    room = Room(args.rooms)
    samples = [(s, read_audio(s.audio_path))
               for s in load_samples(args.lang)[:args.clips]]
    results = []
    for model in args.models:
        for condition, snr in CONDITIONS.items():
            words = letters = total_words = total_letters = 0
            for i, (sample, audio) in enumerate(samples):
                if snr:
                    audio = room(audio, np.random.default_rng(i), snr=snr)
                text = mlx_whisper.transcribe(
                    audio, path_or_hf_repo=model, language=args.token,
                    condition_on_previous_text=False,
                    temperature=(0, 0.4, 0.8))["text"]
                truth, heard = normalize(sample.reference), normalize(text)
                words += errors(truth.split(), heard.split())
                letters += errors(truth, heard)
                total_words += len(truth.split())
                total_letters += len(truth)
                results.append({"model": model, "condition": condition,
                                "case": sample.case_id, "text": text})
            print(Path(model).name, condition, "WER %.3f CER %.3f" % (
                words / total_words, letters / total_letters), flush=True)
    Path(args.output).write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
