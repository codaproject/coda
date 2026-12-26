"""Transcribe and translate one recording the way the live app does.

Audio is fed at real speed, and committed text is translated in the batches
the app would form.
"""
import argparse
import asyncio
import json
from pathlib import Path

from eval_narratives import read_audio
from stream_narratives import MODELS, live_transcriber, stream
from coda.translate.ct2 import CTranslate2Translator
from coda.translate.sentences import SentenceBuffer


def batches(texts):
    """Return the pieces the app sends to the translator."""
    buffer, pieces = SentenceBuffer(), []
    for text in texts:
        buffer.add(text, None, 0)
        if buffer.ready:
            pieces.append(buffer.take()[0])
    if buffer.has_pending:
        pieces.append(buffer.take()[0])
    return pieces


async def main(args):
    transcriber = live_transcriber(args.lang, args.model)
    texts, lag = await stream(transcriber, read_audio(args.recording))
    translator = CTranslate2Translator("nllb-1.3b")
    rows = [{"source": piece,
             "english": await translator.translate(piece, args.lang)}
            for piece in batches(texts)]
    Path(args.output).write_text(
        json.dumps(rows, ensure_ascii=False, indent=1))
    print("lag", round(lag, 1))
    for row in rows:
        print("-", row["source"], "\n   =>", row["english"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("--lang", required=True, choices=MODELS)
    parser.add_argument("--model", help="MLX folder, the current by default")
    parser.add_argument("--output", required=True)
    asyncio.run(main(parser.parse_args()))
