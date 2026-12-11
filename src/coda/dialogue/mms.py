"""Transcription backend for Meta's MMS speech recognition model."""
import asyncio
import logging

import numpy as np
import torch

from coda.config import settings
from . import ChunkedTranscriber

logger = logging.getLogger(__name__)


class MMSTranscriber(ChunkedTranscriber):
    """Transcriber using Meta's MMS, a wav2vec2 CTC model with language adapters.

    See https://huggingface.co/facebook/mms-1b-all. The adapter for the
    language is loaded when the transcriber is built.
    """

    MODELS = ("facebook/mms-1b-all",)
    DEFAULT_MODEL = "facebook/mms-1b-all"
    SAMPLE_RATE = 16000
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
    LANGUAGE_AT_BUILD = True

    @classmethod
    def create(cls, model=None, language=None):
        return cls(model=model or cls.DEFAULT_MODEL,
                   language=language or settings.dialogue.language)

    def __init__(self, model=DEFAULT_MODEL, language="en"):
        code = self.normalize_language(language)
        if code is None:
            raise ValueError(f"MMS has no adapter for language {language!r}, "
                             f"expected one of {list(self.LANGUAGES)}")
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        adapter = self.ADAPTERS[code]
        self.device = "cuda" if settings.dialogue.device == "cuda" \
            and torch.cuda.is_available() else "cpu"
        logger.info(f"Loading MMS model: {model} ({adapter} adapter, "
                    f"device={self.device})")
        self.processor = AutoProcessor.from_pretrained(model,
                                                       target_lang=adapter)
        # The base weights hold one CTC head, replaced by the adapter's
        self.model = Wav2Vec2ForCTC.from_pretrained(
            model, target_lang=adapter, ignore_mismatched_sizes=True
        ).to(self.device).eval()

    def _decode(self, audio):
        inputs = self.processor(audio, sampling_rate=self.SAMPLE_RATE,
                                return_tensors="pt")
        with torch.no_grad():
            logits = self.model(inputs.input_values.to(self.device)).logits
        text = self.processor.batch_decode(torch.argmax(logits, dim=-1))[0]
        return text.replace(self.processor.tokenizer.unk_token, "").strip()

    async def transcribe_audio(self, audio_data, sample_rate=16000,
                               language="en", task="transcribe"):
        # The language is fixed at build and MMS has no translate mode, so
        # language and task are ignored
        try:
            if sample_rate != self.SAMPLE_RATE:
                raise ValueError(f"Expected {self.SAMPLE_RATE} Hz audio, "
                                 f"got {sample_rate}")
            audio = audio_data.astype(np.float32) / 32768.0
            if not audio.size or float(np.max(np.abs(audio))) < 0.001:
                logger.warning("Audio appears to be silent (peak < 0.001)")
                return ""
            # Inference is synchronous, keep it off the event loop
            return await asyncio.to_thread(self._decode, audio)
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""
