"""Cut the narratives at pauses, as inputs for speech translation."""
import argparse
import io
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from faster_whisper.vad import VadOptions, get_speech_timestamps

from audio import RATE, Room
from eval_narratives import CONDITIONS, load_samples, read_audio
from mt_inputs import BENCH


def cut(audio, seconds):
    """Return pieces up to a length, cut in the middle of pauses."""
    options = VadOptions(threshold=0.15, neg_threshold=0.1,
                         min_silence_duration_ms=300, speech_pad_ms=200,
                         max_speech_duration_s=seconds)
    pieces, start, end = [], 0, 0
    for span in get_speech_timestamps(audio, options):
        if span["end"] - start > seconds * RATE and end > start:
            middle = (end + span["start"]) // 2
            pieces.append(audio[start:middle])
            start = middle
        end = span["end"]
    return pieces + [audio[start:]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rooms", default=os.path.expanduser(
        "~/.data/coda_lang/rooms"))
    parser.add_argument("--recordings", nargs="*", default=[],
                        help="Others as <lang>:<file>, without English")
    parser.add_argument("--seconds", type=float, default=25)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cases = json.loads(
        (BENCH / "data/ts/references/cases_ts.json").read_text())
    english = {c["case_id"]: c["narrative"] for c in cases}
    room, items = Room(args.rooms), []
    for lang in ("ts", "zu", "st", "tw"):
        for i, sample in enumerate(load_samples(lang)):
            audio = read_audio(sample.audio_path)
            for condition in ("clean", "bad_room"):
                snr = CONDITIONS[condition]
                heard = room(audio, np.random.default_rng(i), snr=snr) \
                    if snr else audio
                items.append((lang, f"case-{condition}", sample.case_id,
                              heard, english[sample.case_id]))
    for recording in args.recordings:
        lang, path = recording.split(":", 1)
        items.append((lang, "site", path.rsplit("/", 1)[-1],
                      read_audio(path), None))
    rows = []
    for lang, kind, name, audio, text in items:
        for i, piece in enumerate(cut(audio, args.seconds)):
            encoded = io.BytesIO()
            sf.write(encoded, piece, RATE, format="FLAC")
            rows.append({"lang": lang, "kind": kind, "id": f"{name}/{i}",
                         "audio": encoded.getvalue(), "english": text,
                         "seconds": len(piece) / RATE})
    print(len(rows), "pieces, longest", max(r["seconds"] for r in rows))
    pq.write_table(pa.Table.from_pylist(rows), args.output)
