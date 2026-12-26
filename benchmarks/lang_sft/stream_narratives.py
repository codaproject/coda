"""Transcribe our narratives through CODA's live WhisperLiveKit backend.

Audio is fed at the speed it was spoken, since the streaming engine decodes
whatever has arrived. Results are added to the output after each clip.
"""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np

from audio import RATE, Room
from eval_narratives import CONDITIONS, load_samples, read_audio
from scoring import score
from coda.config import settings
from coda.dialogue import whisper_livekit
from coda.dialogue.finetuned_whisper import FINETUNED_MODELS, FinetunedWhisper

STEP = 0.25
MODELS = {"ts": "anv-tso-turbo", "zu": "anv-zul-turbo",
          "st": "anv-sot-turbo", "tw": "akan-turbo"}
# Has no published checkpoint, so it needs --model
FINETUNED_MODELS["akan-turbo"] = FinetunedWhisper(
    ct2=None, mlx=None, language="tw", decode_language="yo",
    condition_on_previous_text=False)


def live_transcriber(lang, model=None):
    """Return CODA's live backend with its own or a local MLX checkpoint."""
    settings.set("dialogue.whisper_livekit.backend", "mlx-whisper")
    if model:
        # Keeps the decoding options of the current checkpoint
        whisper_livekit.get_model_path = lambda name, mlx: model
    return whisper_livekit.WhisperLiveKitTranscriber(
        MODELS[lang], language=lang)


async def stream(transcriber, audio):
    """Return the committed texts and the seconds needed after the end."""
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    end = None

    async def microphone():
        nonlocal end
        step = int(RATE * STEP)
        start = time.monotonic()
        for i in range(0, len(pcm), step):
            due = start + (i + step) / RATE
            await asyncio.sleep(max(0, due - time.monotonic()))
            yield pcm[i:i + step].tobytes()
        end = time.monotonic()

    texts = [event.text async for event in transcriber.stream(microphone())
             if event.committed]
    return texts, time.monotonic() - end


async def main(args):
    transcriber = live_transcriber(args.lang, args.model)
    room = Room(args.rooms)
    samples = [(s, read_audio(s.audio_path))
               for s in load_samples(args.lang)[:args.clips]]
    results = []
    for condition in args.conditions:
        for i, (sample, audio) in enumerate(samples):
            if CONDITIONS[condition]:
                audio = room(audio, np.random.default_rng(i),
                             snr=CONDITIONS[condition])
            texts, lag = await stream(transcriber, audio)
            text = " ".join(texts)
            results.append({"condition": condition, "case": sample.case_id,
                            "reference": sample.reference, "text": text,
                            "committed": texts,
                            "lag": round(lag, 1)})
            Path(args.output).write_text(
                json.dumps(results, ensure_ascii=False, indent=1))
        rows = [r for r in results if r["condition"] == condition]
        rates = score([(r["reference"], r["text"]) for r in rows])
        print(args.lang, condition,
              " ".join(f"{k} {v:.3f}" for k, v in rates.items()),
              "lag", max(r["lag"] for r in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=MODELS)
    parser.add_argument("--model", help="MLX folder, the current by default")
    parser.add_argument("--rooms", default=os.path.expanduser(
        "~/.data/coda_lang/rooms"))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                        choices=CONDITIONS)
    parser.add_argument("--clips", type=int)
    parser.add_argument("--output", required=True)
    asyncio.run(main(parser.parse_args()))
