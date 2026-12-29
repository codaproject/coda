"""Transcription backends for Meta's MMS speech recognition model."""
import asyncio
import logging

import numpy as np

from coda.config import settings
from . import ChunkedTranscriber

logger = logging.getLogger(__name__)

MODELS = ("facebook/mms-1b-all",)
SAMPLE_RATE = 16000
# Receptive field of the wav2vec2 feature encoder, the shortest input it takes
MIN_SAMPLES = 400
LANGUAGES = {
    "ar": "Arabic", "bn": "Bengali", "en": "English", "es": "Spanish",
    "fr": "French", "sw": "Swahili", "ts": "Tsonga", "tw": "Twi",
    "zu": "Zulu",
}
# ISO 639-3 code of each language's adapter
ADAPTERS = {
    "ar": "ara", "bn": "ben", "en": "eng", "es": "spa", "fr": "fra",
    "sw": "swh", "ts": "tso", "tw": "aka", "zu": "zul",
}


class MMSModel:
    """An MMS checkpoint with the adapter of one language loaded.

    Runs on CUDA when dialogue.device asks for it, otherwise on the Apple GPU
    when there is one, otherwise on the CPU.
    """

    def __init__(self, model, language):
        if model not in MODELS:
            raise ValueError(f"Unknown MMS model {model!r}, "
                             f"expected one of {list(MODELS)}")
        if language not in ADAPTERS:
            raise ValueError(f"MMS has no adapter for language {language!r}, "
                             f"expected one of {list(ADAPTERS)}")
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        adapter = ADAPTERS[language]
        if settings.dialogue.device == "cuda" and torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        logger.info(f"Loading MMS model: {model} ({adapter} adapter, "
                    f"device={self.device})")
        self.processor = AutoProcessor.from_pretrained(model,
                                                       target_lang=adapter)
        # The base weights hold one CTC head, replaced by the adapter's
        self.model = Wav2Vec2ForCTC.from_pretrained(
            model, target_lang=adapter, ignore_mismatched_sizes=True
        ).to(self.device).eval()
        # Seconds of audio per output frame
        self.frame_sec = self.model.config.inputs_to_logits_ratio / SAMPLE_RATE

    def words(self, audio):
        """Return (start, end, word) for each word in audio, in seconds."""
        if len(audio) < MIN_SAMPLES:
            return []
        import torch

        inputs = self.processor(audio, sampling_rate=SAMPLE_RATE,
                                return_tensors="pt")
        with torch.no_grad():
            logits = self.model(inputs.input_values.to(self.device)).logits
        ids = torch.argmax(logits, dim=-1)[0]
        tokenizer = self.processor.tokenizer
        decoded = tokenizer.decode(ids, output_word_offsets=True)
        words = []
        for item in decoded.word_offsets:
            word = item["word"].replace(tokenizer.unk_token, "")
            if word:
                words.append((item["start_offset"] * self.frame_sec,
                              item["end_offset"] * self.frame_sec, word))
        return words


class MMSTranscriber(ChunkedTranscriber):
    """Chunked transcriber using Meta's MMS, a wav2vec2 CTC model.

    See https://huggingface.co/facebook/mms-1b-all. The adapter for the
    language is loaded when the transcriber is built.
    """

    MODELS = MODELS
    DEFAULT_MODEL = MODELS[0]
    LANGUAGES = LANGUAGES
    LANGUAGE_AT_BUILD = True

    @classmethod
    def create(cls, model=None, language=None):
        return cls(model=model or cls.DEFAULT_MODEL,
                   language=language or settings.dialogue.language)

    def __init__(self, model=MODELS[0], language="en"):
        self.mms = MMSModel(model,
                            self.normalize_language(language) or language)

    def transcribe_piece(self, audio, language):
        return " ".join(word for _, _, word in self.mms.words(audio))

    async def transcribe_audio(self, audio_data, sample_rate=16000,
                               language="en", task="transcribe"):
        # The language is fixed at build and MMS has no translate mode, so
        # language and task are ignored
        try:
            if sample_rate != SAMPLE_RATE:
                raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, "
                                 f"got {sample_rate}")
            audio = audio_data.astype(np.float32) / 32768.0
            if not audio.size or float(np.max(np.abs(audio))) < 0.001:
                logger.warning("Audio appears to be silent (peak < 0.001)")
                return ""
            # Inference is synchronous, keep it off the event loop
            words = await asyncio.to_thread(self.mms.words, audio)
            return " ".join(word for _, _, word in words)
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""


class MMSStreamingASR:
    """An MMS model as a WhisperLiveKit LocalAgreement speech recognizer.

    Provides what WhisperLiveKit's OnlineASRProcessor calls. Each word counts
    as a segment, so committed audio can be trimmed at any word's end. Words
    start with a space and join with no separator, as WhisperLiveKit's
    Whisper backends give them.
    """

    sep = ""
    tokenizer = None
    confidence_validation = False
    buffer_trimming = "segment"
    buffer_trimming_sec = 15
    original_language = None
    backend_choice = "mms"

    def __init__(self, mms):
        self.mms = mms

    def transcribe(self, audio, init_prompt=""):
        # CTC decoding takes no prompt
        return self.mms.words(audio)

    def ts_words(self, words):
        from whisperlivekit.timed_objects import ASRToken
        return [ASRToken(start, end, " " + word)
                for start, end, word in words]

    def segments_end_ts(self, words):
        return [end for _, end, _ in words]

    def use_vad(self):
        pass
