"""Voice embeddings from the Resemblyzer voice encoder."""
import logging

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "resemblyzer-0.1.4"
SAMPLE_RATE = 16000


class Embedder:
    """Return 256-d unit voice embeddings, loading the encoder on first use."""

    def __init__(self, device="cpu"):
        self.device = device
        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:
            from resemblyzer import VoiceEncoder
            logger.info("Loading the Resemblyzer voice encoder")
            self._encoder = VoiceEncoder(device=self.device, verbose=False)
        return self._encoder

    def embed_enrollment(self, wav_path):
        """Return one embedding of a recording, with its silences trimmed."""
        from resemblyzer import preprocess_wav
        return self.encoder.embed_utterance(preprocess_wav(wav_path))

    def embed_chunk(self, audio):
        """Return one embedding of 16 kHz int16 or float32 audio."""
        from resemblyzer.audio import normalize_volume
        audio = np.asarray(audio)
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32) / 32768.0
        audio = normalize_volume(audio, -30, increase_only=True)
        return self.encoder.embed_utterance(audio)

    def embed_windows(self, wav_path, rate=4.0):
        """Return sliding-window embeddings of a recording and their times.

        Silence is kept, so that the window center times in seconds match the
        recording.
        """
        import librosa
        from resemblyzer.audio import normalize_volume
        audio, _ = librosa.load(wav_path, sr=SAMPLE_RATE)
        audio = normalize_volume(audio, -30, increase_only=True)
        _, partials, slices = self.encoder.embed_utterance(
            audio, return_partials=True, rate=rate)
        times = np.array([(s.start + s.stop) / 2 / SAMPLE_RATE
                          for s in slices])
        return partials, times
