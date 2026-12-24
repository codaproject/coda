"""Transcription of a whole recording in one pass, for imported audio files.

Live dialogue streams through WhisperLiveKit; an imported file is instead
transcribed directly by the Whisper model the live transcriber already has
loaded, so no second copy is held in memory:

- WhisperLiveKit on faster-whisper: its WhisperModel.
- WhisperLiveKit on mlx-whisper: its MLX model, looked up by path.
- The faster-whisper backend: its WhisperModel.

Fallback: other backends (Speechmatics, OpenAI realtime, IndicConformer,
openai-whisper, and WhisperLiveKit's other backends and policies) cannot
transcribe a file this way. For them a faster-whisper model is loaded once
and kept: the fine-tune for the dialogue language if there is one, else
FALLBACK_MODEL. The result's ``fallback`` says so, for the user to see, since
this model may transcribe worse than the live setup. Speechmatics is never
called for files, as it is a paid service.
"""
import logging
from dataclasses import dataclass
from functools import lru_cache

from .finetuned_whisper import FINETUNED_MODELS, decode_options

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
# MLX reports no progress, so a recording is transcribed in pieces of about
# this length, cut in pauses
MLX_PIECE_SEC = 300
FALLBACK_MODEL = "small"


@dataclass
class RecordingTranscript:
    # Texts of Whisper's segments, which end in pauses
    segments: list[str]
    # The model that transcribed it
    model: str
    # Why the live transcriber's model was not used, None if it was
    fallback: str | None = None

    @property
    def text(self):
        return " ".join(self.segments)


def fallback_model(language):
    """Return the faster-whisper model for a language without a Whisper
    live transcriber: its fine-tune if there is one, else the default."""
    for name, spec in FINETUNED_MODELS.items():
        if spec.language == language:
            return name
    return FALLBACK_MODEL


@lru_cache(maxsize=1)
def _load_fallback(name):
    from .faster_whisper import FasterWhisperTranscriber
    return FasterWhisperTranscriber(model_size=name).model


def clear_fallback():
    """Free the fallback model, for when the live transcriber changes."""
    _load_fallback.cache_clear()


def _with_faster_whisper(model, audio, language, condition, progress):
    segments, info = model.transcribe(
        audio, language=language, condition_on_previous_text=condition,
        vad_filter=True)
    texts = []
    for segment in segments:
        texts.append(segment.text.strip())
        if progress and info.duration:
            progress(min(segment.end / info.duration, 1.0))
    return [t for t in texts if t]


def _pieces(audio):
    """Cut audio into back-to-back pieces of about MLX_PIECE_SEC, at the end
    of speech, covering all of it. None if it holds no speech.

    Nothing is trimmed, as Whisper's output can change with where the audio
    starts; a recording shorter than MLX_PIECE_SEC is one piece.
    """
    from faster_whisper.vad import get_speech_timestamps

    spans = get_speech_timestamps(audio)
    if not spans:
        return []
    target = MLX_PIECE_SEC * SAMPLE_RATE
    cuts = [0]
    for span in spans:
        if span["end"] - cuts[-1] >= target and span["end"] < len(audio):
            cuts.append(span["end"])
    cuts.append(len(audio))
    return list(zip(cuts, cuts[1:]))


def _with_mlx(transcribe, path, audio, language, condition, progress):
    pieces = _pieces(audio)
    texts = []
    for i, (start, end) in enumerate(pieces, 1):
        result = transcribe(audio[start:end], path_or_hf_repo=path,
                            language=language,
                            condition_on_previous_text=condition, verbose=None)
        texts += [s["text"].strip() for s in result["segments"]]
        if progress:
            progress(i / len(pieces))
    return [t for t in texts if t]


def transcribe_recording(transcriber, model_name, backend, audio, language,
                         progress=None):
    """Transcribe 16 kHz mono ``audio`` in ``language`` with the live
    transcriber's model, else the fallback model (see the module docstring).

    ``model_name`` and ``backend`` are the live transcriber's. ``progress`` is
    called with the fraction done, from 0 to 1.
    """
    asr = getattr(getattr(transcriber, "_engine", None), "asr", None)
    # WhisperLiveKit's LocalAgreement backend classes; its other backends
    # fall back
    asr_kind = type(asr).__name__
    whisper_model = getattr(transcriber, "model", None)
    if asr_kind == "FasterWhisperASR":
        lan, condition = decode_options(model_name, language)
        segments = _with_faster_whisper(asr.model, audio, lan, condition,
                                        progress)
    elif asr_kind == "MLXWhisper":
        lan, condition = decode_options(model_name, language)
        segments = _with_mlx(asr.model, asr.model_size_or_path, audio, lan,
                             condition, progress)
    elif backend == "faster-whisper" and whisper_model is not None:
        lan, condition = decode_options(model_name, language)
        segments = _with_faster_whisper(whisper_model, audio, lan, condition,
                                        progress)
    else:
        name = fallback_model(language)
        reason = (f"{backend} can't transcribe files, so this was "
                  f"transcribed with faster-whisper {name}")
        logger.warning("Audio import: %s", reason)
        lan, condition = decode_options(name, language)
        segments = _with_faster_whisper(_load_fallback(name), audio, lan,
                                        condition, progress)
        return RecordingTranscript(segments, name, reason)
    return RecordingTranscript(segments, model_name)
