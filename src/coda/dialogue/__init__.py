__all__ = ["AudioProcessor", "Transcriber", "ChunkedTranscriber",
           "StreamingTranscriber", "TranscriptEvent", "create_transcriber",
           "get_transcriber_models", "get_transcriber_languages", "TRANSCRIBER_BACKENDS"]

import os
import logging
import tempfile
import time
import uuid
from dataclasses import dataclass
from typing import AsyncIterator, Optional, Tuple

import gilda
import numpy as np
from scipy.io import wavfile

from coda.config import settings
from .util import has_speech, split_at_pauses

logger = logging.getLogger(__name__)

# Default chunk length (seconds) used by the live app's audio pipeline.
DEFAULT_CHUNK_DURATION = 3

# Selectable transcription backends, chosen via dialogue.transcriber_backend
# (see coda.config). whisper, faster-whisper, indic-conformer and mms are
# chunked, whisper-livekit, speechmatics and openai stream.
TRANSCRIBER_BACKENDS = ("whisper", "faster-whisper", "speechmatics",
                        "openai", "whisper-livekit", "indic-conformer",
                        "mms")


def _load_backend_class(backend: str):
    """Import and return the Transcriber subclass for `backend`.

    Only the requested backend is imported, so a deployment needn't install
    every backend's dependencies. Raises ImportError if its deps are missing.
    """
    if backend == "whisper":
        from .whisper import WhisperTranscriber
        return WhisperTranscriber
    if backend == "faster-whisper":
        from .faster_whisper import FasterWhisperTranscriber
        return FasterWhisperTranscriber
    if backend == "speechmatics":
        from .speechmatics import SpeechmaticsTranscriber
        return SpeechmaticsTranscriber
    if backend == "openai":
        from .openai_realtime import OpenAITranscriber
        return OpenAITranscriber
    if backend == "whisper-livekit":
        from .whisper_livekit import WhisperLiveKitTranscriber
        return WhisperLiveKitTranscriber
    if backend == "indic-conformer":
        from .indic_conformer import IndicConformerTranscriber
        return IndicConformerTranscriber
    if backend == "mms":
        from .mms import MMSTranscriber
        return MMSTranscriber
    raise ValueError(
        f"Unknown transcriber backend {backend!r}; "
        f"choose from {TRANSCRIBER_BACKENDS}"
    )


def create_transcriber(backend: str = None, model: str = None,
                       language: str = None, **kwargs):
    """Build a Transcriber for the named backend, optionally with a model.

    Defaults to the dialogue.transcriber_backend config value. A backend that
    fixes its language when built is built for `language`, if given.
    """
    backend = (backend or settings.dialogue.transcriber_backend).lower()
    cls = _load_backend_class(backend)
    if language and cls.LANGUAGE_AT_BUILD:
        return cls.create(model=model, language=language)
    return cls.create(model=model)


def get_transcriber_models(backend: str) -> dict:
    """Return the selectable models for one backend, loaded on demand.

    Each backend class declares its own `MODELS` and `DEFAULT_MODEL`. Importing
    the backend can fail if its optional dependencies aren't installed; callers
    should surface that to the user (e.g. as a UI warning).
    """
    cls = _load_backend_class(backend.lower())
    cls.check_available()
    return {"models": list(cls.MODELS), "default_model": cls.DEFAULT_MODEL}


def language_transcriber(language):
    """Return the transcriber backend and model the settings give a language.

    The model is None for the backend's own default.
    """
    dialogue = settings.dialogue
    entry = dialogue.language_transcribers.get(language) or {}
    backend = entry.get("backend") or dialogue.transcriber_backend
    if entry.get("model"):
        return backend, entry["model"]
    if backend == dialogue.transcriber_backend:
        return backend, dialogue.transcriber_model or None
    return backend, None


def get_transcriber_languages(backend: str) -> dict:
    """Return supported language codes and display names without loading a model."""
    return dict(_load_backend_class(backend.lower()).LANGUAGES)


class AudioProcessor:
    def __init__(self, sample_rate=16000, chunk_duration=DEFAULT_CHUNK_DURATION,
                 start_time=None):
        """Initialize audio processor.

        Parameters
        ----------
        sample_rate :
            Audio sample rate (16000 Hz for Whisper)
        chunk_duration :
            Duration of audio chunks to process (seconds)
        start_time :
            Unix time of the first captured sample; chunk timestamps are derived
            from this plus the chunk's position. Defaults to now.
        """
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_size = int(sample_rate * chunk_duration)
        self.audio_buffer = np.array([], dtype=np.int16)
        self.start_time = start_time if start_time is not None else time.time()
        self.samples_emitted = 0

    def add_audio(self, audio_data: bytes) -> bool:
        """Add audio data to buffer

        Returns
        -------
        True if buffer has enough data for processing
        """
        # Convert bytes to numpy array
        audio_array = np.frombuffer(audio_data, dtype=np.int16)
        self.audio_buffer = np.concatenate([self.audio_buffer, audio_array])

        # Check if we have enough audio for processing
        return len(self.audio_buffer) >= self.chunk_size

    def get_chunk(self) -> Optional[Tuple[str, float, np.ndarray]]:
        """Get a chunk of audio for processing with unique ID and timestamp.

        Returns
        -------
        Optional[Tuple[str, float, np.ndarray]]
            Tuple of (chunk_id, timestamp, audio_data) if chunk is ready, None otherwise
            timestamp is Unix time (seconds since epoch)
        """
        if len(self.audio_buffer) >= self.chunk_size:
            chunk_id = str(uuid.uuid4())
            # Timestamp from audio position, not processing time
            timestamp = self.start_time + self.samples_emitted / self.sample_rate
            chunk = self.audio_buffer[:self.chunk_size]
            self.audio_buffer = self.audio_buffer[self.chunk_size:]
            self.samples_emitted += self.chunk_size
            return (chunk_id, timestamp, chunk)
        return None

    def clear_buffer(self):
        """Clear the audio buffer"""
        self.audio_buffer = np.array([], dtype=np.int16)


@dataclass
class TranscriptEvent:
    """One unit of transcription output.

    Chunked backends emit one `committed=True` event per audio chunk. Streaming
    backends additionally emit `committed=False` interim previews.
    """
    id: str
    timestamp: float
    text: str
    committed: bool = True
    speaker: Optional[int] = None


class Transcriber:
    """Abstract transcription backend.

    Turns a stream of raw int16 PCM byte blobs into an async iterator of
    TranscriptEvents.
    """
    # Selectable models for this backend, surfaced in the settings UI.
    MODELS = ()
    DEFAULT_MODEL = None
    LANGUAGES = {}
    LANGUAGE_ALIASES = {}
    # Whether the language is fixed when the backend is built, so changing it
    # means building the backend again
    LANGUAGE_AT_BUILD = False
    # Longest piece of a recording to transcribe at once, by default within
    # the 30 seconds Whisper decodes in one window
    MAX_PIECE_SEC = 28

    @classmethod
    def normalize_language(cls, code):
        """Resolve aliases and return a supported code, or None."""
        if not code:
            return None
        code = code.strip()
        code = cls.LANGUAGE_ALIASES.get(code, code)
        return code if code in cls.LANGUAGES else None

    @classmethod
    def check_available(cls):
        """Raise if this backend cannot run here, explaining why."""

    @classmethod
    def create(cls, model=None):
        """Instantiate this backend with an optional model selection."""
        raise NotImplementedError

    async def stream(self, audio: AsyncIterator[bytes], *,
                     language: str = "en",
                     task: str = "transcribe") -> AsyncIterator[TranscriptEvent]:
        raise NotImplementedError

    def transcribe_recording(self, audio, language="en", progress=None):
        """Return the texts of a recording, transcribed piece by piece.

        Takes 16 kHz mono float32 samples. Calls `progress` with the fraction
        done after each piece.
        """
        pieces = split_at_pauses(audio, self.MAX_PIECE_SEC)
        texts = []
        for i, piece in enumerate(pieces, 1):
            if has_speech(piece):
                texts.append(self.transcribe_piece(piece, language))
            if progress:
                progress(i / len(pieces))
        return [text for text in texts if text]

    def transcribe_piece(self, audio, language):
        """Return the text of one piece of a recording.

        Not implemented by backends that only transcribe live audio.
        """
        raise NotImplementedError


class ChunkedTranscriber(Transcriber):
    """Transcriber that decodes fixed-length chunks independently.

    Buffers incoming audio into DEFAULT_CHUNK_DURATION-second chunks via
    AudioProcessor and transcribes each one, emitting a single committed event
    per chunk.
    """
    async def stream(self, audio: AsyncIterator[bytes], *,
                     language: str = "en",
                     task: str = "transcribe") -> AsyncIterator[TranscriptEvent]:
        processor = AudioProcessor()
        async for data in audio:
            if not processor.add_audio(data):
                continue
            while True:
                result = processor.get_chunk()
                if result is None:
                    break
                chunk_id, timestamp, chunk = result
                text = await self.transcribe_audio(
                    chunk, language=language, task=task
                )
                yield TranscriptEvent(id=chunk_id, timestamp=timestamp,
                                      text=text, committed=True)

    async def transcribe_audio(self, audio_data: np.ndarray,
                               sample_rate: int = 16000,
                               language: str = "en",
                               task: str = "transcribe") -> str:
        try:
            # Convert int16 to float32
            audio_float = audio_data.astype(np.float32) / 32768.0

            # Log audio diagnostics
            rms = float(np.sqrt(np.mean(audio_float ** 2)))
            peak = float(np.max(np.abs(audio_float)))
            logger.info(f"Audio chunk: {len(audio_float)} samples, "
                        f"rms={rms:.4f}, peak={peak:.4f}, "
                        f"language={language}, task={task}")
            if peak < 0.001:
                logger.warning("Audio appears to be silent (peak < 0.001)")
                return ""

            # Create temporary WAV file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                wavfile.write(tmp_file.name, sample_rate, audio_float)
                tmp_filename = tmp_file.name

            # Transcribe with Whisper
            result = await self.transcribe_file(
                tmp_filename,
                language=language,
                task=task,
                fp16=getattr(self, "fp16", False),
                verbose=False
            )

            # Clean up temp file
            os.unlink(tmp_filename)

            # Log raw result for debugging
            raw_text = result.get("text", "").strip()
            segments = result.get("segments", [])
            if segments:
                probs = [f"{s.get('no_speech_prob', 0):.2f}" for s in segments]
                logger.debug(f"Raw transcription ({language}/{task}): "
                             f"{raw_text!r}")
                logger.info(f"Segment no_speech_probs: {probs}")
            else:
                logger.debug(f"Raw transcription ({language}/{task}): "
                             f"{raw_text!r} (no segments)")

            # Filter segments based on no_speech_prob to avoid hallucinations
            # during silence (e.g., "thank you for watching").
            # Only applied for English - Whisper's no_speech_prob is
            # unreliable for other languages.
            text = self._filter_segments(result, language=language)
            return text

        except Exception as e:
            logger.error(f"Transcription error: {e}")
            # Show full trace
            import traceback
            traceback.print_exc()
            return ""

    async def transcribe_file(self, file_path: str, language: str = "en",
                              task: str = "transcribe",
                              fp16: bool = False, verbose: bool = False):
        raise NotImplementedError

    def _filter_segments(self, result: dict, language: str = "en") -> str:
        """Extract text from transcription result.

        Subclasses may override this to filter segments based on
        backend-specific criteria.

        Parameters
        ----------
        result :
            The result dictionary from the transcription backend

        Returns
        -------
        str
            Transcription text
        """
        return result.get("text", "").strip()


class StreamingTranscriber(Transcriber):
    """Base for backends that maintain a continuous streaming session.

    Unlike ChunkedTranscriber, these decode an open-ended audio stream with
    their own buffering/commit policy and emit interim previews plus committed
    lines. Subclasses implement `stream`.
    """
    async def stream(self, audio: AsyncIterator[bytes], *,
                     language: str = "en",
                     task: str = "transcribe") -> AsyncIterator[TranscriptEvent]:
        raise NotImplementedError


