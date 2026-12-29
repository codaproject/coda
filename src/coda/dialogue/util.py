"""Helpers shared by the transcribers."""
from functools import cache

import numpy as np

SAMPLE_RATE = 16000
# Samples in a tenth of a second, over which loudness is measured
FRAME = SAMPLE_RATE // 10


def split_at_pauses(audio, max_sec):
    """Return the pieces of a recording, none longer than max_sec seconds.

    Each piece ends at the quietest moment of the second half of its longest
    length, so the pieces cover all of the recording.
    """
    if len(audio) <= max_sec * SAMPLE_RATE:
        return [audio]
    count = len(audio) // FRAME
    loudness = np.abs(audio[:count * FRAME]).reshape(count, FRAME).mean(axis=1)
    loudness = np.convolve(loudness, np.ones(3), "same")
    pieces, start = [], 0
    while (count - start) > max_sec * 10:
        first = start + max_sec * 5
        end = first + int(np.argmin(loudness[first:start + max_sec * 10]))
        pieces.append(audio[start * FRAME:end * FRAME])
        start = end
    return pieces + [audio[start * FRAME:]]


def has_speech(audio):
    """Return whether the pause detector finds any speech in audio."""
    from faster_whisper.vad import get_speech_timestamps

    return bool(get_speech_timestamps(audio))


@cache
def get_whisper_languages():
    """Share Whisper's language names across its transcription backends."""
    from whisper.tokenizer import LANGUAGES

    return {code: name.title() for code, name in LANGUAGES.items()}
