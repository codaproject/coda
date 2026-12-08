import asyncio
import base64
import contextlib
import json
import logging
import os
import time
import uuid

import numpy as np
import websockets

from coda.config import settings

from . import StreamingTranscriber, TranscriptEvent
from .util import get_whisper_languages

logger = logging.getLogger(__name__)

DELTA = "conversation.item.input_audio_transcription.delta"
COMPLETED = "conversation.item.input_audio_transcription.completed"
FAILED = "conversation.item.input_audio_transcription.failed"


class LinearResampler:
    """Resample a stream of int16 frames by linear interpolation."""

    def __init__(self, rate_in, rate_out):
        self.step = rate_in / rate_out
        # Last sample of the previous frame, at position 0
        self.last = 0.0
        # Position of the next output sample
        self.t = 1.0

    def __call__(self, frame):
        x = np.concatenate([[self.last], frame.astype(np.float32)])
        times = np.arange(self.t, len(x) - 1 + 1e-9, self.step)
        out = np.interp(times, np.arange(len(x)), x)
        end = times[-1] if times.size else self.t - self.step
        self.t = end + self.step - (len(x) - 1)
        self.last = x[-1]
        return np.round(out).astype(np.int16)


class OpenAITranscriber(StreamingTranscriber):
    """Transcriber using OpenAI's Realtime transcription API.

    A recording is streamed over one session. The session has no server-side
    turn detection, so the audio buffer is committed after a pause in speech
    or once it reaches MAX_TURN_S, and each committed turn yields one
    transcript.
    """
    URL = "wss://api.openai.com/v1/realtime?intent=transcription"
    # Sample rate the API takes PCM audio at
    API_RATE = 24000
    MODELS = ("gpt-transcribe", "gpt-live-transcribe")
    DEFAULT_MODEL = "gpt-transcribe"
    LANGUAGES = {**get_whisper_languages(),
                 "ts": "Tsonga", "zu": "Zulu", "st": "Sesotho"}
    # Languages the API takes as a hint, others are named in the prompt
    HINT_LANGUAGES = {
        "af", "ar", "az", "be", "bg", "bs", "ca", "cs", "cy", "da", "de",
        "el", "en", "es", "et", "fa", "fi", "fr", "gl", "he", "hi", "hr",
        "hu", "hy", "id", "is", "it", "iw", "ja", "kk", "kn", "ko", "lt",
        "lv", "mi", "mk", "mr", "ms", "ne", "nl", "no", "pl", "pt", "ro",
        "ru", "sk", "sl", "sr", "sv", "sw", "ta", "th", "tl", "tr", "uk",
        "ur", "vi", "zh",
    }
    # Silence after speech that ends a turn
    PAUSE_S = 0.6
    MAX_TURN_S = 15
    # Frame RMS (int16) above which a frame counts as speech
    SPEECH_RMS = 300

    @classmethod
    def check_available(cls):
        if not cls._resolve_api_key():
            raise ValueError("No OpenAI API key is set")

    @classmethod
    def create(cls, model=None):
        return cls(model=model or cls.DEFAULT_MODEL)

    def __init__(self, api_key=None, model=None):
        self.api_key = api_key or self._resolve_api_key()
        if not self.api_key:
            raise ValueError(
                "No OpenAI API key; set OPENAI_API_KEY or pass api_key"
            )
        self.model = model or self.DEFAULT_MODEL

    @staticmethod
    def _resolve_api_key():
        """Resolve the key from OPENAI_API_KEY or config secrets."""
        return (os.environ.get("OPENAI_API_KEY")
                or settings.llm.openai.get("api_key") or "").strip()

    async def stream(self, audio, *, language="en", task="transcribe",
                     sample_rate=16000):
        """Transcribe raw 16-bit PCM over one realtime session.

        Transcript deltas are emitted as previews and each completed turn as
        a committed event, in the order the turns were committed. The task is
        ignored, the API only transcribes.
        """
        transcription = {"model": self.model}
        code = self.normalize_language(language)
        if code in self.HINT_LANGUAGES:
            transcription["languages"] = [code]
        elif code:
            transcription["prompt"] = \
                f"The speech is in {self.LANGUAGES[code]}."
        else:
            logger.warning("Language %r not listed for OpenAI, detecting it",
                           language)
        session = {"type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": self.API_RATE},
            "transcription": transcription,
            "turn_detection": None,
        }}}
        state = {"commits": 0, "emitted": 0, "finished": False}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with websockets.connect(self.URL,
                                      additional_headers=headers) as ws:
            await ws.send(json.dumps({"type": "session.update",
                                      "session": session}))
            await self._await_event(ws, "session.updated")
            sender = asyncio.create_task(
                self._send_audio(ws, audio, sample_rate, state))
            # Commit order, text so far and final text of each turn
            order, deltas, done = [], {}, {}
            try:
                async for raw in ws:
                    event = json.loads(raw)
                    kind = event["type"]
                    if kind == "input_audio_buffer.committed":
                        order.append(event["item_id"])
                    elif kind == DELTA:
                        item = event["item_id"]
                        deltas[item] = deltas.get(item, "") + event["delta"]
                        yield TranscriptEvent(
                            id=uuid.uuid4().hex, timestamp=time.time(),
                            text=" ".join(deltas.values()).strip(),
                            committed=False)
                    elif kind in (COMPLETED, FAILED):
                        if kind == FAILED:
                            logger.error("Transcription failed: %s",
                                         event.get("error"))
                        done[event["item_id"]] = event.get("transcript", "")
                        while order and order[0] in done:
                            item = order.pop(0)
                            deltas.pop(item, None)
                            text = done.pop(item).strip()
                            state["emitted"] += 1
                            if text:
                                yield TranscriptEvent(
                                    id=item, timestamp=time.time(),
                                    text=text, committed=True)
                        if state["finished"] and \
                                state["emitted"] == state["commits"]:
                            break
                    elif kind == "error":
                        raise RuntimeError(f"OpenAI error: {event['error']}")
            finally:
                sender.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await sender

    async def _send_audio(self, ws, audio, sample_rate, state):
        """Forward audio, committing a turn after each pause in speech."""
        resample = LinearResampler(sample_rate, self.API_RATE)
        buffered = silence = 0.0
        speech = False

        async def commit():
            state["commits"] += 1
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        async for data in audio:
            frame = np.frombuffer(data, dtype=np.int16)
            if not frame.size:
                continue
            pcm = resample(frame).tobytes()
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm).decode(),
            }))
            seconds = frame.size / sample_rate
            buffered += seconds
            rms = np.sqrt(np.mean(frame.astype(np.float32) ** 2))
            if rms > self.SPEECH_RMS:
                speech = True
                silence = 0.0
            else:
                silence += seconds
            if (speech and silence >= self.PAUSE_S) or \
                    buffered >= self.MAX_TURN_S:
                await commit()
                buffered = silence = 0.0
                speech = False
        # The API rejects commits of less than 100 ms of audio
        if buffered >= 0.1:
            await commit()
        state["finished"] = True
        if state["emitted"] == state["commits"]:
            await ws.close()

    @staticmethod
    async def _await_event(ws, expected):
        """Read events until the expected one arrives, raising on error."""
        async for raw in ws:
            event = json.loads(raw)
            if event["type"] == expected:
                return event
            if event["type"] == "error":
                raise RuntimeError(f"OpenAI error: {event['error']}")
