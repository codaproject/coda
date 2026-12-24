from types import SimpleNamespace

import numpy as np

from coda.dialogue import batch

AUDIO = np.zeros(16000, dtype=np.float32)


# Named as WhisperLiveKit's LocalAgreement backends
class FasterWhisperASR(SimpleNamespace):
    pass


class MLXWhisper(SimpleNamespace):
    pass


class WhisperASR(SimpleNamespace):
    pass


class FakeWhisperModel:
    def __init__(self):
        self.kwargs = None

    def transcribe(self, audio, **kwargs):
        self.kwargs = kwargs
        segments = [SimpleNamespace(text=" Ndzi ", end=5.0),
                    SimpleNamespace(text="khohlola.", end=10.0)]
        return iter(segments), SimpleNamespace(duration=10.0)


def test_reuses_whisperlivekit_faster_whisper_model():
    model = FakeWhisperModel()
    live = SimpleNamespace(
        _engine=SimpleNamespace(asr=FasterWhisperASR(model=model)))
    progress = []
    result = batch.transcribe_recording(
        live, "anv-tso-turbo", "whisper-livekit", AUDIO, "ts", progress.append)
    assert result == batch.RecordingTranscript(["Ndzi", "khohlola."],
                                               "anv-tso-turbo")
    assert result.text == "Ndzi khohlola."
    assert model.kwargs["language"] == "sw"
    assert model.kwargs["condition_on_previous_text"] is False
    assert progress == [0.5, 1.0]


def test_reuses_whisperlivekit_mlx_model_in_pieces(monkeypatch):
    calls = []

    def transcribe(audio, **kwargs):
        calls.append(kwargs)
        return {"segments": [{"text": f" part{len(calls)} "}, {"text": " "}]}

    asr = MLXWhisper(model=transcribe, model_size_or_path="/models/tso")
    monkeypatch.setattr(batch, "_pieces",
                        lambda audio: [(0, 8000), (8000, 16000)])
    progress = []
    result = batch.transcribe_recording(
        SimpleNamespace(_engine=SimpleNamespace(asr=asr)), "anv-tso-turbo",
        "whisper-livekit", AUDIO, "ts", progress.append)
    assert result.text == "part1 part2" and result.fallback is None
    assert calls[0]["path_or_hf_repo"] == "/models/tso"
    assert calls[0]["language"] == "sw"
    assert progress == [0.5, 1.0]


def test_reuses_faster_whisper_backend_model():
    model = FakeWhisperModel()
    result = batch.transcribe_recording(
        SimpleNamespace(model=model), "small", "faster-whisper", AUDIO, "en")
    assert result.text == "Ndzi khohlola." and result.fallback is None
    assert model.kwargs["language"] == "en"


def test_other_backends_fall_back_with_a_message(monkeypatch):
    loaded = []
    monkeypatch.setattr(batch, "_load_fallback",
                        lambda name: loaded.append(name) or FakeWhisperModel())
    result = batch.transcribe_recording(
        SimpleNamespace(), None, "speechmatics", AUDIO, "ts")
    assert result.model == "anv-tso-turbo" and loaded == ["anv-tso-turbo"]
    assert "speechmatics" in result.fallback
    assert "anv-tso-turbo" in result.fallback


def test_fallback_model_is_the_language_finetune_else_default():
    assert batch.fallback_model("zu") == "anv-zul-turbo"
    assert batch.fallback_model("bn") == batch.FALLBACK_MODEL


def test_pieces_cover_all_audio_cut_at_speech_ends(monkeypatch):
    import faster_whisper.vad

    sec = batch.SAMPLE_RATE
    audio = np.zeros(700 * sec, dtype=np.float32)
    spans = [{"start": 2 * sec, "end": 200 * sec},
             {"start": 210 * sec, "end": 320 * sec},
             {"start": 330 * sec, "end": 650 * sec}]
    monkeypatch.setattr(faster_whisper.vad, "get_speech_timestamps",
                        lambda audio: spans)
    # Cut once a piece reaches MLX_PIECE_SEC, nothing trimmed
    assert batch._pieces(audio) == [(0, 320 * sec), (320 * sec, 650 * sec),
                                    (650 * sec, 700 * sec)]


def test_short_recording_is_one_whole_piece(monkeypatch):
    import faster_whisper.vad

    audio = np.zeros(30 * batch.SAMPLE_RATE, dtype=np.float32)
    monkeypatch.setattr(faster_whisper.vad, "get_speech_timestamps",
                        lambda audio: [{"start": 17152, "end": 448096}])
    assert batch._pieces(audio) == [(0, len(audio))]


def test_silence_gives_no_pieces():
    assert batch._pieces(np.zeros(16000 * 5, dtype=np.float32)) == []


def test_other_whisperlivekit_backends_fall_back(monkeypatch):
    monkeypatch.setattr(batch, "_load_fallback",
                        lambda name: FakeWhisperModel())
    # openai-whisper's model also has transcribe, with another signature
    live = SimpleNamespace(_engine=SimpleNamespace(
        asr=WhisperASR(model=SimpleNamespace(transcribe=None))))
    result = batch.transcribe_recording(
        live, "small", "whisper-livekit", AUDIO, "en")
    assert result.fallback and result.model == batch.FALLBACK_MODEL
