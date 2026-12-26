"""Simulate interview recordings from close-microphone speech."""
import io
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

RATE = 16000


def decode(source):
    """Return mono 16 kHz float32 samples of encoded bytes or a file."""
    source = io.BytesIO(source) if isinstance(source, bytes) else str(source)
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:
        divisor = np.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor)
    return audio.astype(np.float32)


def scale_to_snr(speech, noise, snr):
    power = (speech ** 2).mean() / max((noise ** 2).mean(), 1e-10)
    return noise * np.sqrt(power / 10 ** (snr / 10))


class Room:
    """Room echo, background noise, a second voice, and level changes.

    `directory` is the unpacked OpenSLR 28 collection of room responses and
    point-source noises.
    """

    def __init__(self, directory):
        root = Path(directory)
        real = root / "real_rirs_isotropic_noises"
        self.responses = sorted(p for p in real.glob("*.wav")
                                if "rir" in p.name.lower())
        self.responses += sorted(
            (root / "simulated_rirs/smallroom").rglob("*.wav"))[::20]
        self.responses += sorted(
            (root / "simulated_rirs/mediumroom").rglob("*.wav"))[::20]
        self.noises = sorted((root / "pointsource_noises").glob("*.wav"))

    def reverberate(self, audio, rng):
        response = decode(rng.choice(self.responses))
        peak = int(np.abs(response).argmax())
        response = response[peak:] / np.abs(response).max()
        return fftconvolve(audio, response)[:len(audio)].astype(np.float32)

    def noise(self, length, rng):
        noise = decode(rng.choice(self.noises))
        start = rng.integers(len(noise))
        return np.resize(np.roll(noise, -start), length)

    def __call__(self, audio, rng, voice=None, snr=(5, 25)):
        audio = self.reverberate(audio, rng)
        audio = audio + scale_to_snr(audio, self.noise(len(audio), rng),
                                     rng.uniform(*snr))
        if voice is not None:
            voice = self.reverberate(np.resize(voice, len(audio)), rng)
            audio = audio + scale_to_snr(audio, voice, rng.uniform(12, 25))
        gain = 10 ** (rng.uniform(-25, 0) / 20)
        return (audio / max(np.abs(audio).max(), 1e-6) * gain).astype(
            np.float32)
