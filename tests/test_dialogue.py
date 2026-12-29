"""Tests for the transcriber, decoupled from grounding.

A fake transcribe_file lets us exercise transcribe_audio without loading a
real Whisper model or any network/grounder.
"""
import asyncio
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from coda.config import settings
from coda.dialogue import (
    ChunkedTranscriber,
    TRANSCRIBER_BACKENDS,
    TranscriptEvent,
    Transcriber,
    language_transcriber,
)
from coda.dialogue.faster_whisper import FasterWhisperTranscriber
from coda.dialogue.finetuned_whisper import decode_options
from coda.dialogue.indic_conformer import IndicConformerTranscriber
from coda.dialogue import local_agreement, mlx_whisper, openai_realtime, \
    whisper_livekit
from coda.dialogue.local_agreement import ContextASRProcessor, \
    OnlineASRProcessor
from coda.dialogue import mms
from coda.dialogue.mms import MMSTranscriber
from coda.dialogue.openai_realtime import LinearResampler, OpenAITranscriber
from coda.dialogue.util import SAMPLE_RATE, split_at_pauses
from coda.dialogue.mlx_whisper import TEMPERATURES, best_decode, \
    decode_in_one_pass, limit_retries
from coda.dialogue.whisper_livekit import WhisperLiveKitTranscriber, \
    _events_from_response, _collapse_inner, _collapse_loops, _loop_span


class _FakeTranscriber(ChunkedTranscriber):
    async def transcribe_file(self, file_path, language="en", task="transcribe",
                              fp16=False, verbose=False):
        return {"text": "patient had a fever", "segments": []}


async def test_transcribe_audio_returns_text():
    transcriber = _FakeTranscriber()
    audio = np.full(16000, 1000, dtype=np.int16)  # non-silent
    text = await transcriber.transcribe_audio(audio)
    assert isinstance(text, str)
    assert text == "patient had a fever"


async def test_transcribe_audio_silent_returns_empty_string():
    transcriber = _FakeTranscriber()
    audio = np.zeros(16000, dtype=np.int16)  # silent -> early return
    text = await transcriber.transcribe_audio(audio)
    assert text == ""


async def test_chunked_stream_yields_committed_event():
    transcriber = _FakeTranscriber()
    # One 3-second chunk of non-silent audio (16 kHz * 3s = 48000 int16 samples)
    pcm = np.full(48000, 1000, dtype=np.int16).tobytes()

    async def audio():
        yield pcm

    events = [ev async for ev in transcriber.stream(audio())]
    assert len(events) == 1
    ev = events[0]
    assert isinstance(ev, TranscriptEvent)
    assert ev.committed is True
    assert ev.text == "patient had a fever"
    assert isinstance(ev.id, str) and ev.id
    assert isinstance(ev.timestamp, float)


def test_faster_whisper_backend_registered():
    assert "faster-whisper" in TRANSCRIBER_BACKENDS


def _faster_whisper_without_model():
    # Bypass __init__ to avoid downloading/loading a real model.
    transcriber = object.__new__(FasterWhisperTranscriber)
    transcriber.no_speech_threshold = 0.6
    return transcriber


def test_faster_whisper_filter_drops_silent_segments_english():
    transcriber = _faster_whisper_without_model()
    result = {
        "text": "ignored",
        "segments": [
            {"text": "patient had a fever", "no_speech_prob": 0.1},
            {"text": " thank you for watching", "no_speech_prob": 0.9},
        ],
    }
    assert transcriber._filter_segments(result, language="en") == \
        "patient had a fever"


def test_faster_whisper_filter_uses_higher_threshold_non_english():
    transcriber = _faster_whisper_without_model()
    # no_speech_prob 0.7 exceeds the English threshold but not the 0.8
    # non-English floor, so the segment is kept.
    result = {
        "text": "ignored",
        "segments": [{"text": "জ্বর ছিল", "no_speech_prob": 0.7}],
    }
    assert transcriber._filter_segments(result, language="bn") == "জ্বর ছিল"


def test_finetuned_models_selectable():
    for cls in (FasterWhisperTranscriber, WhisperLiveKitTranscriber):
        for model, language in (("anv-tso-turbo", "ts"),
                                ("anv-zul-turbo", "zu"),
                                ("anv-sot-turbo", "st"),
                                ("coda-tso-turbo", "ts"),
                                ("coda-zul-turbo", "zu"),
                                ("coda-sot-turbo", "st"),
                                ("coda-twi-turbo", "tw")):
            assert model in cls.MODELS
            assert cls.normalize_language(language) == language


def test_decode_options():
    assert decode_options("anv-tso-turbo", "ts") == ("sw", False)
    assert decode_options("anv-zul-turbo", "zu") == ("en", False)
    assert decode_options("coda-sot-turbo", "st") == ("en", False)
    assert decode_options("coda-twi-turbo", "tw") == ("yo", False)
    assert decode_options("small", "ts") == ("ts", True)
    assert decode_options("small", "en") == ("en", True)


def test_indic_conformer_backend_registered():
    assert "indic-conformer" in TRANSCRIBER_BACKENDS


def test_indic_conformer_rejects_unknown_decoding():
    with pytest.raises(ValueError):
        IndicConformerTranscriber(decoding="beam")


def test_indic_conformer_decoding_strategies():
    assert IndicConformerTranscriber.DEFAULT_MODEL in \
        IndicConformerTranscriber.MODELS
    assert IndicConformerTranscriber.normalize_language("bn") == "bn"
    assert IndicConformerTranscriber.normalize_language("en") is None


def _indic_conformer_without_model(decoding="ctc"):
    # Bypass __init__ to avoid downloading a real model.
    transcriber = object.__new__(IndicConformerTranscriber)
    transcriber.decoding = decoding
    transcriber.model = lambda wav, language, dec: "জ্বর ছিল"
    return transcriber


def _speech(seconds, pauses=()):
    audio = np.full(seconds * SAMPLE_RATE, 0.5, dtype=np.float32)
    for second in pauses:
        audio[second * SAMPLE_RATE:(second + 1) * SAMPLE_RATE] = 0
    return audio


def test_recording_is_split_at_pauses():
    audio = _speech(70, pauses=(20, 45))
    pieces = split_at_pauses(audio, 28)
    assert np.array_equal(np.concatenate(pieces), audio)
    ends = np.cumsum([len(piece) for piece in pieces]) / SAMPLE_RATE
    assert 20 <= ends[0] <= 21 and 45 <= ends[1] <= 46


@pytest.mark.parametrize("seconds", [0, 1, 28, 29, 100])
def test_recording_without_pauses_is_split_by_length(seconds):
    audio = _speech(seconds)
    pieces = split_at_pauses(audio, 28)
    assert sum(map(len, pieces)) == len(audio)
    assert all(len(piece) < 28.2 * SAMPLE_RATE for piece in pieces)


def test_recording_is_transcribed_by_the_loaded_model(monkeypatch):
    monkeypatch.setattr("coda.dialogue.has_speech", lambda piece: piece.any())
    lengths, progress = [], []
    transcriber = _indic_conformer_without_model()
    transcriber.model = lambda wav, language, dec: \
        lengths.append(wav.shape[1]) or f"{language}{len(lengths)}"
    audio = np.concatenate([_speech(20), np.zeros(20 * SAMPLE_RATE,
                                                  dtype=np.float32)])
    texts = transcriber.transcribe_recording(audio, "bn", progress.append)
    assert texts == [f"bn{i + 1}" for i in range(len(lengths))]
    assert max(lengths) <= transcriber.MAX_PIECE_SEC * SAMPLE_RATE
    # The silent end is not transcribed
    assert len(texts) < len(progress) and progress[-1] == 1


def test_whisper_livekit_transcribes_a_recording_as_it_does_live():
    asr = SimpleNamespace(
        transcribe=lambda audio: [" Ndzi", " khohlola."],
        ts_words=lambda words: [SimpleNamespace(text=word) for word in words])
    transcriber = object.__new__(WhisperLiveKitTranscriber)
    transcriber._engine = SimpleNamespace(asr=asr)
    assert transcriber.transcribe_piece(_speech(1), "ts") == "Ndzi khohlola."


def test_faster_whisper_transcribes_a_recording_with_the_fine_tune_options():
    calls = []
    segment = SimpleNamespace(text=" Ndzi khohlola.", no_speech_prob=0,
                              start=0, end=1)
    transcriber = _faster_whisper_without_model()
    transcriber.model_size, transcriber.vad_filter = "coda-tso-turbo", True
    transcriber.model = SimpleNamespace(transcribe=lambda audio, **kwargs: (
        calls.append(kwargs) or [segment], None))
    assert transcriber.transcribe_piece(_speech(1), "ts") == "Ndzi khohlola."
    assert calls[0]["language"] == "sw"
    assert calls[0]["condition_on_previous_text"] is False


def test_live_only_backends_do_not_transcribe_recordings(monkeypatch):
    monkeypatch.setattr("coda.dialogue.has_speech", lambda piece: True)
    with pytest.raises(NotImplementedError):
        Transcriber().transcribe_recording(_speech(1))


async def test_indic_conformer_transcribes_audio():
    transcriber = _indic_conformer_without_model()
    audio = np.full(16000, 1000, dtype=np.int16)
    assert await transcriber.transcribe_audio(audio, language="bn") == "জ্বর ছিল"


async def test_indic_conformer_unsupported_language_returns_empty_string():
    transcriber = _indic_conformer_without_model()
    audio = np.full(16000, 1000, dtype=np.int16)
    assert await transcriber.transcribe_audio(audio, language="en") == ""


async def test_indic_conformer_rejects_wrong_sample_rate():
    transcriber = _indic_conformer_without_model()
    audio = np.full(16000, 1000, dtype=np.int16)
    assert await transcriber.transcribe_audio(
        audio, sample_rate=8000, language="bn") == ""


async def test_indic_conformer_does_not_block_the_event_loop():
    transcriber = _indic_conformer_without_model()
    transcriber.model = lambda wav, language, dec: time.sleep(0.3) or "জ্বর"
    audio = np.full(16000, 1000, dtype=np.int16)
    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    beat = asyncio.create_task(heartbeat())
    await transcriber.transcribe_audio(audio, language="bn")
    beat.cancel()
    assert ticks > 5


def test_mms_backend_registered():
    assert "mms" in TRANSCRIBER_BACKENDS
    assert set(mms.ADAPTERS) == set(mms.LANGUAGES)
    assert "facebook/mms-1b-all" in WhisperLiveKitTranscriber.MODELS
    assert "tw" in WhisperLiveKitTranscriber.LANGUAGES


def test_mms_rejects_unsupported_language():
    with pytest.raises(ValueError):
        MMSTranscriber(language="st")


def test_mms_rejects_unknown_model():
    with pytest.raises(ValueError):
        MMSTranscriber(model="small", language="tw")


class _FakeMMSProcessor:
    tokenizer = SimpleNamespace(
        unk_token="<unk>",
        decode=lambda ids, output_word_offsets: SimpleNamespace(word_offsets=[
            {"word": "n<unk>ani", "start_offset": 0, "end_offset": 5},
            {"word": "<unk>", "start_offset": 6, "end_offset": 7},
            {"word": "yɛ", "start_offset": 8, "end_offset": 10},
        ]))

    def __call__(self, audio, sampling_rate, return_tensors):
        return SimpleNamespace(input_values=torch.zeros(1, len(audio)))


def _mms_without_model():
    model = object.__new__(mms.MMSModel)
    model.device = "cpu"
    model.frame_sec = 0.02
    model.processor = _FakeMMSProcessor()
    model.model = lambda values: SimpleNamespace(logits=torch.zeros(1, 10, 3))
    return model


def test_mms_words_have_times_and_no_unknown_tokens():
    words = _mms_without_model().words(np.zeros(16000, dtype=np.float32))
    assert words == [(0.0, 0.1, "nani"), (0.16, 0.2, "yɛ")]


def test_mms_skips_audio_too_short_to_decode():
    assert _mms_without_model().words(np.zeros(399, dtype=np.float32)) == []


def _mms_transcriber_without_model():
    transcriber = object.__new__(MMSTranscriber)
    transcriber.mms = _mms_without_model()
    return transcriber


async def test_mms_transcribes_audio():
    audio = np.full(16000, 1000, dtype=np.int16)
    assert await _mms_transcriber_without_model().transcribe_audio(audio) \
        == "nani yɛ"


async def test_mms_silent_audio_returns_empty_string():
    audio = np.zeros(16000, dtype=np.int16)
    assert await _mms_transcriber_without_model().transcribe_audio(audio) \
        == ""


async def test_mms_rejects_wrong_sample_rate():
    audio = np.full(16000, 1000, dtype=np.int16)
    assert await _mms_transcriber_without_model().transcribe_audio(
        audio, sample_rate=8000) == ""


def test_mms_streaming_asr_gives_whisper_style_words():
    asr = mms.MMSStreamingASR(_mms_without_model())
    words = asr.transcribe(np.zeros(16000, dtype=np.float32))
    tokens = asr.ts_words(words)
    assert asr.sep.join(token.text for token in tokens) == " nani yɛ"
    assert [(token.start, token.end) for token in tokens] == \
        [(0.0, 0.1), (0.16, 0.2)]
    assert asr.segments_end_ts(words) == [0.1, 0.2]


def test_whisper_livekit_backend_registered():
    assert "whisper-livekit" in TRANSCRIBER_BACKENDS


def test_whisper_livekit_events_from_response():
    # A line's text is extended across responses (and the first line repeats);
    # only the new suffix per line should be emitted, plus changed previews.
    # start values are HMS strings, matching the real server.
    responses = [
        {"lines": [{"text": "hello there", "start": "0:00:00.00",
                    "end": "0:00:01.00"}],
         "buffer_transcription": "how are"},
        {"lines": [{"text": "hello there how are you", "start": "0:00:00.00",
                    "end": "0:00:02.00"}],
         "buffer_transcription": "today"},
        {"lines": [{"text": "hello there how are you", "start": "0:00:00.00",
                    "end": "0:00:02.00"},
                   {"text": "fine thanks", "start": "0:00:02.00",
                    "end": "0:00:03.00"}],
         "buffer_transcription": ""},
    ]
    state = {"emitted": {}, "preview": ""}
    events = []
    for msg in responses:
        events.extend(_events_from_response(msg, state))

    committed = [e.text for e in events if e.committed]
    previews = [e.text for e in events if not e.committed]
    assert committed == ["hello there", "how are you", "fine thanks"]
    assert previews == ["how are", "today"]
    assert all(e.committed in (True, False) for e in events)


def test_whisper_livekit_unbounded_retention_keeps_words():
    from whisperlivekit.timed_objects import ASRToken
    from whisperlivekit.tokens_alignment import TokensAlignment

    alignment = TokensAlignment(None, SimpleNamespace(diarization=False), None)
    alignment._retention_seconds = math.inf
    alignment.all_tokens = [ASRToken(0, 1, "fever"), ASRToken(900, 901, "cough")]
    alignment.current_line_tokens = list(alignment.all_tokens)
    alignment._prune()
    assert len(alignment.current_line_tokens) == 2


def test_loop_span():
    assert _loop_span("had fever fever fever fever and".split()) == (1, 5, 1)
    assert _loop_span("a b a b a b a b a".split()) == (0, 9, 2)
    assert _loop_span("sick for two two weeks".split()) is None
    assert _loop_span("yes yes yes".split()) is None


def test_limit_retries():
    asr = SimpleNamespace(model=lambda audio, **kwargs: kwargs)
    limit_retries(asr)
    assert asr.model(None, language="en") == {
        "language": "en", "temperature": TEMPERATURES}
    # The first decode is greedy, and at most two retries follow
    assert TEMPERATURES[0] == 0 and len(TEMPERATURES) <= 3


def test_decode_in_one_pass():
    calls = []

    def decode(audio, **kwargs):
        calls.append((len(audio), kwargs))
        # The first decode stops at the token limit in its second word
        mlx_whisper.DECODES.cut_off = len(calls) == 1
        words = [{"word": " cough", "start": 0.5, "end": 2.0},
                 {"word": " fe", "start": 2.0, "end": 5.0}][:3 - len(calls)]
        return {"language": "sw", "segments": [
            {"start": 0.5, "end": words[-1]["end"], "words": words}]}

    asr = SimpleNamespace(model=decode)
    limit_retries(asr)
    decode_in_one_pass(asr)
    segments = asr.model(np.zeros(80000), language="sw")["segments"]
    assert [length for length, _ in calls] == [80000, 48000]
    assert calls[0][1] == {
        "language": "sw", "temperature": TEMPERATURES,
        "hallucination_silence_threshold": math.nan}
    assert [(w["word"], w["start"], w["end"]) for s in segments
            for w in s["words"]] == [(" cough", 0.5, 2.0), (" cough", 2.5, 4.0)]


def test_best_decode():
    def decode(compression_ratio, avg_logprob):
        return SimpleNamespace(compression_ratio=compression_ratio,
                               avg_logprob=avg_logprob)

    # A repetitive decode is the most probable one, and is passed over
    loop, unsure, worse = decode(9.0, -0.1), decode(1.5, -1.2), decode(1.4, -1.6)
    assert best_decode([loop, unsure, worse]) is unsure
    # With only repetitive decodes, the most probable one is kept
    assert best_decode([decode(9.0, -0.3), loop]) is loop


def test_collapse_inner():
    assert _collapse_inner("thePorPorPorPorPorPo") == "thePor"
    assert _collapse_inner("hahaha") == "hahaha"
    assert _collapse_inner("kakhulu") == "kakhulu"
    assert _collapse_inner("abababab.") == "ab."


def test_collapse_loops():
    from whisperlivekit.timed_objects import ASRToken

    asr = SimpleNamespace(ts_words=lambda text: [
        ASRToken(i, i + 1, word) for i, word in enumerate(text.split())])
    _collapse_loops(asr)
    words = asr.ts_words("she had fever, Fever fever fever and cough")
    assert [w.text for w in words] == ["she", "had", "fever,", "and", "cough"]
    assert (words[2].start, words[2].end) == (2, 6)
    words = asr.ts_words("I think I think I think I think I")
    assert [w.text for w in words] == ["I", "think"]
    assert words[1].end == 8
    words = asr.ts_words("of thePorPorPorPorPor")
    assert [w.text for w in words] == ["of", "thePor"]
    words = asr.ts_words("of \ufffd\ufffd thePor\ufffdPorPorPor fever")
    assert [w.text for w in words] == ["of", "thePor", "fever"]
    assert words[0].end == 2


async def test_whisper_livekit_stream_keeps_every_word(monkeypatch):
    import whisperlivekit

    processors = []

    class FakeAudioProcessor:
        def __init__(self, transcription_engine):
            self.tokens_alignment = SimpleNamespace()
            self.transcription = OnlineASRProcessor(EdgeDeafASR())
            processors.append(self)

        async def create_tasks(self):
            async def results():
                return
                yield
            return results()

        async def process_audio(self, data):
            pass

        async def cleanup(self):
            pass

    async def audio():
        return
        yield

    monkeypatch.setattr(whisperlivekit, "AudioProcessor", FakeAudioProcessor)
    transcriber = WhisperLiveKitTranscriber.__new__(WhisperLiveKitTranscriber)
    transcriber._engine = SimpleNamespace(asr=EdgeDeafASR())
    assert [e async for e in transcriber.stream(audio())] == []
    [processor] = processors
    assert isinstance(processor.transcription, ContextASRProcessor)
    assert processor.tokens_alignment._retention_seconds == math.inf


def test_language_transcriber(monkeypatch):
    dialogue = settings.dialogue
    monkeypatch.setitem(dialogue, "transcriber_backend", "whisper-livekit")
    monkeypatch.setitem(dialogue, "transcriber_model", "large-v3-turbo")
    monkeypatch.setitem(dialogue, "language_transcribers", {
        "bn": {"backend": "indic-conformer"},
        "zu": {"model": "anv-zul-turbo"}})
    assert language_transcriber("en") == ("whisper-livekit", "large-v3-turbo")
    assert language_transcriber("bn") == ("indic-conformer", None)
    assert language_transcriber("zu") == ("whisper-livekit", "anv-zul-turbo")


def test_whisper_dtw_runs_in_one_thread_at_a_time(monkeypatch):
    running, most = [0], [0]

    def dtw_cpu(x):
        running[0] += 1
        most[0] = max(most[0], running[0])
        time.sleep(0.01)
        running[0] -= 1
        return x

    timing = SimpleNamespace(dtw_cpu=dtw_cpu)
    monkeypatch.setitem(sys.modules, "mlx_whisper.timing", timing)
    whisper_livekit._serialize_dtw()
    whisper_livekit._serialize_dtw()
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(timing.dtw_cpu, range(8))) == list(range(8))
    assert most[0] == 1


def test_openai_backend_registered():
    assert "openai" in TRANSCRIBER_BACKENDS


def test_linear_resampler_is_continuous_across_frames():
    x = (np.sin(np.arange(1000) / 7) * 10000).astype(np.int16)
    whole = LinearResampler(16000, 24000)(x)
    resample = LinearResampler(16000, 24000)
    parts = [resample(f) for f in np.split(x, [333, 583])]
    assert abs(len(whole) - 1500) <= 1
    assert np.array_equal(np.concatenate(parts), whole)


class FakeRealtime:
    def __init__(self):
        self.sent = []
        self.events = asyncio.Queue()
        self.events.put_nowait({"type": "session.updated"})

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def send(self, msg):
        msg = json.loads(msg)
        self.sent.append(msg)
        if msg["type"] != "input_audio_buffer.commit":
            return
        n = sum(m["type"] == msg["type"] for m in self.sent)
        await self.events.put({"type": "input_audio_buffer.committed",
                               "item_id": f"item{n}"})
        if n == 2:
            for i in (2, 1):
                await self.events.put({"type": openai_realtime.COMPLETED,
                                       "item_id": f"item{i}",
                                       "transcript": f"turn {i}"})

    async def close(self):
        await self.events.put(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self.events.get()
        if event is None:
            raise StopAsyncIteration
        return json.dumps(event)


async def test_openai_stream_commits_turns_in_order(monkeypatch):
    fake = FakeRealtime()
    monkeypatch.setattr(openai_realtime.websockets, "connect",
                        lambda *args, **kwargs: fake)
    speech = np.full(4000, 1000, np.int16).tobytes()
    silence = np.zeros(4000, np.int16).tobytes()

    async def audio():
        for frame in [speech] * 2 + [silence] * 3 + [speech] * 2:
            yield frame

    transcriber = OpenAITranscriber(api_key="key")
    events = [e async for e in transcriber.stream(audio(), language="ts")]
    assert [e.text for e in events] == ["turn 1", "turn 2"]
    transcription = fake.sent[0]["session"]["audio"]["input"]["transcription"]
    assert "languages" not in transcription
    assert "Tsonga" in transcription["prompt"]
    appended = [m for m in fake.sent
                if m["type"] == "input_audio_buffer.append"]
    assert len(appended) == 7


class EdgeDeafASR:
    """Hears a word every half second, but not the ones at the edges.

    Each sample of its audio is the number of the word being said.
    """
    sep, tokenizer, confidence_validation = " ", None, False
    jitter = 0
    buffer_trimming, buffer_trimming_sec = "segment", 15

    def transcribe(self, audio, init_prompt=None):
        return audio[4000::8000]

    def ts_words(self, heard):
        texts = [f" {int(n)}" for n in heard]
        texts[:1], texts[-2:] = [" uh"], [f" um{len(heard)}"] * 2
        from whisperlivekit.timed_objects import ASRToken
        self.jitter = -self.jitter
        return [ASRToken(i / 2 + self.jitter, i / 2 + 0.5 + self.jitter, t)
                for i, t in enumerate(texts[:len(heard)])]


@pytest.fixture
def speech(monkeypatch):
    """Take every sample but the zeros of a silence for speech."""
    def spans(audio, options):
        said = np.flatnonzero(audio)
        return [{"start": said[0], "end": said[-1] + 1}] if len(said) else []
    monkeypatch.setattr(local_agreement, "get_speech_timestamps", spans)


@pytest.mark.parametrize("jitter", [0, 0.2])
@pytest.mark.parametrize("silence", [None, 0.5, 8])
def test_context_processor_commits_each_word_once(speech, silence, jitter):
    asr = EdgeDeafASR()
    asr.jitter = jitter
    online = ContextASRProcessor(asr)
    words = []
    for second in range(60):
        chunk = np.repeat([2.0 * second, 2 * second + 1], 8000)
        online.insert_audio_chunk(chunk.astype(np.float32))
        words += online.process_iter()[0]
        assert len(online.audio_buffer) <= 25 * 16000
        if silence and second == 30:
            words += online.start_silence()[0]
            online.end_silence(silence, words[-1].end)
    words += online.finish()[0]
    heard = [int(w.text) for w in words if w.text.strip().isdigit()]
    # The samples of a short pause are zero
    heard = [n for n in heard if n]
    assert heard == sorted(set(heard))
    # Only the words around a pause are at an edge
    missing = set(range(1, 118)) - set(heard)
    assert missing <= ({60, 61, 62} if silence else set())


def test_context_processor_commits_everything_at_a_pause(speech):
    online = ContextASRProcessor(EdgeDeafASR())
    online.insert_audio_chunk(np.repeat(np.arange(1, 11.0), 8000))
    assert online.process_iter()[0] == []
    online.insert_audio_chunk(np.zeros(16000))
    words = [w.text.strip() for w in online.process_iter()[0]]
    assert words[1:10] == [str(n) for n in range(2, 11)]
    assert online.process_iter()[0] == online.finish()[0] == []


def test_context_processor_commits_a_short_answer(speech):
    from whisperlivekit.timed_objects import ASRToken
    asr = EdgeDeafASR()
    asr.ts_words = lambda heard: [ASRToken(0, 0.6, " no")]
    online = ContextASRProcessor(asr)
    for commit in (online.start_silence, online.finish):
        online.insert_audio_chunk(np.ones(9600))
        assert online.process_iter()[0] == []
        assert [w.text for w in commit()[0]] == [" no"]
        assert commit()[0] == []
        online.end_silence(8, 1)


@pytest.mark.parametrize("before, after, expected", [
    ("she cannot", "she can not eat now", "she cannot eat now"),
    ("she can not", "she cannot eat now", "she can not eat now"),
    ("a three-month-old", "a three month old baby", "a three-month-old baby"),
    ("no fever no", "no fever no cough", "no fever no cough")])
def test_lookahead_buffer_word_split_differently(before, after, expected):
    from whisperlivekit.timed_objects import ASRToken

    def decode(text):
        # Letters take as long in both decodes
        words, end = [], 0
        for word in text.split():
            start, end = end, end + 0.1 * len(word)
            words.append(ASRToken(start, end, f" {word}"))
        return words

    buffer = local_agreement.LookaheadBuffer()
    buffer.last_committed_time = 0
    buffer.horizon = math.inf
    buffer.insert(decode(before), 0)
    committed = buffer.flush(agreed=False)
    buffer.insert(decode(after), 0)
    committed += buffer.flush(agreed=False)
    assert "".join(word.text for word in committed).split() \
        == expected.split()


@pytest.mark.parametrize("stuck", [9, 24, 28])
def test_context_processor_survives_a_stuck_decode(speech, stuck):
    asr = EdgeDeafASR()
    online = ContextASRProcessor(asr)
    words = []
    for second in range(29):
        chunk = np.repeat([2.0 * second, 2 * second + 1], 8000)
        online.insert_audio_chunk(chunk)
        asr.transcribe = EdgeDeafASR().transcribe if second != stuck \
            else lambda audio, init_prompt=None: []
        words += online.process_iter()[0]
    if stuck == 28:
        online.insert_audio_chunk(np.full(8000, 58.0))
    words += online.finish()[0]
    heard = [int(w.text) for w in words if w.text.strip().isdigit()]
    assert heard == list(range(1, heard[-1] + 1))
    assert heard[-1] >= 53


def test_context_processor_drops_words_without_speech(speech):
    online = ContextASRProcessor(EdgeDeafASR())
    online.insert_audio_chunk(np.zeros(80000))
    assert online.process_iter()[0] == []
    online.insert_audio_chunk(np.repeat(np.arange(1, 11.0), 8000))
    words = [w.text.strip() for w in online.finish()[0]]
    assert words[:8] == [str(n) for n in range(1, 9)]
