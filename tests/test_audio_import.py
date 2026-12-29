import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from coda.app import server
from coda.app.documents import UnreadableAudio


class FakeTranslator:
    def __init__(self):
        self.batches = []

    async def translate(self, text, source_language, language_name=None):
        self.batches.append(text)
        return f"EN({text})"


@pytest.fixture
def fake_import(monkeypatch):
    """Transcribe with a fake that reports progress, translate with a fake."""
    translator = FakeTranslator()
    calls = {}

    def transcribe_audio(data, transcriber, language, progress):
        calls["language"] = language
        progress(0.5)
        progress(1.0)
        return ["Ndzi khohlola. Ndza", "vabya."]

    monkeypatch.setattr(server, "transcribe_audio", transcribe_audio)
    monkeypatch.setattr(server, "import_translator", lambda: translator)
    monkeypatch.setattr(server, "get_language_name", lambda code: code)
    monkeypatch.setattr(server, "active_inference_sessions", set())
    monkeypatch.setattr(server, "settings_changing", False)
    monkeypatch.setattr(server, "audio_importing", False)
    return translator, calls


def post_audio(name="visit.m4a", **params):
    response = TestClient(server.app).post(
        "/document-text", params={"name": name, **params}, content=b"audio")
    lines = [json.loads(line) for line in response.text.splitlines()]
    return response, lines


def test_english_audio_is_transcribed_with_progress(fake_import, monkeypatch):
    monkeypatch.setattr(server, "current_language", "en")
    response, lines = post_audio()
    assert response.headers["content-type"] == "application/x-ndjson"
    assert lines[:-1] == [{"progress": 45}, {"progress": 90}]
    assert lines[-1] == {
        "text": "Ndzi khohlola. Ndza vabya.", "original_text": None,
        "transcribed": True, "language": "en",
        "transcriber_backend": server.current_transcriber_backend,
        "transcriber_model": server.current_transcriber_model}
    assert fake_import[0].batches == []
    assert server.audio_importing is False


def test_other_languages_keep_both_texts(fake_import, monkeypatch):
    monkeypatch.setattr(server, "current_language", "ts")
    response, lines = post_audio()
    translator, calls = fake_import
    assert calls["language"] == "ts"
    # Translated in sentence batches, as live transcripts are
    assert translator.batches == ["Ndzi khohlola.", "Ndza vabya."]
    assert lines[-3:-1] == [{"progress": 95}, {"progress": 100}]
    assert lines[-1]["original_text"] == "Ndzi khohlola. Ndza vabya."
    assert lines[-1]["text"] == "EN(Ndzi khohlola.) EN(Ndza vabya.)"


def test_recording_has_its_own_language(fake_import, monkeypatch):
    monkeypatch.setattr(server, "current_language", "en")
    monkeypatch.setattr(server, "recording_transcriber", lambda code: code)
    monkeypatch.setattr(server, "recording_model",
                        lambda code: ("faster-whisper", f"coda-{code}"))
    result = post_audio(language="ts")[1][-1]
    assert fake_import[1]["language"] == result["language"] == "ts"
    assert result["text"] == "EN(Ndzi khohlola.) EN(Ndza vabya.)"
    assert result["transcriber_model"] == "coda-ts"
    assert server.current_language == "en"


def test_recording_is_transcribed_by_the_model_of_its_language(monkeypatch):
    live = SimpleNamespace(LANGUAGE_AT_BUILD=False)
    monkeypatch.setattr(server, "transcriber", live)
    monkeypatch.setattr(server, "current_language", "en")
    monkeypatch.setattr(server, "current_transcriber_backend", "faster-whisper")
    monkeypatch.setattr(server, "current_transcriber_model", "small")
    monkeypatch.setattr(server, "create_transcriber", lambda *args: args)
    dialogue = server.settings.dialogue
    monkeypatch.setitem(dialogue, "transcriber_backend", "faster-whisper")
    monkeypatch.setitem(dialogue, "transcriber_model", "small")
    monkeypatch.setitem(dialogue, "language_transcribers", {})
    assert server.recording_transcriber("en") is live
    assert server.recording_transcriber("pt") is live
    monkeypatch.setitem(dialogue, "language_transcribers",
                        {"zu": {"model": "coda-zul-turbo"}})
    assert server.recording_transcriber("pt") is live
    assert server.recording_transcriber("zu") == \
        ("faster-whisper", "coda-zul-turbo", "zu")
    live.LANGUAGE_AT_BUILD = True
    assert server.recording_transcriber("en") is live
    assert server.recording_transcriber("pt") == \
        ("faster-whisper", "small", "pt")


def test_language_name_comes_from_the_backend_of_the_language(monkeypatch):
    monkeypatch.setattr(server, "current_language", "bn")
    monkeypatch.setattr(server, "current_transcriber_backend",
                        "indic-conformer")
    dialogue = server.settings.dialogue
    monkeypatch.setitem(dialogue, "transcriber_backend", "faster-whisper")
    monkeypatch.setitem(dialogue, "language_transcribers",
                        {"bn": {"backend": "indic-conformer"}})
    assert server.get_language_name("sw") == "Swahili"
    assert server.get_language_name("bn") == "Bengali"


async def test_languages_of_the_site_come_first(monkeypatch):
    monkeypatch.setattr(server, "current_transcriber_backend", "faster-whisper")
    monkeypatch.setitem(server.settings.dialogue, "language", "tw")
    codes = [language["code"] for language in await server.get_languages()]
    assert codes[:2] == ["en", "tw"] and len(codes) == len(set(codes)) > 50


@pytest.mark.parametrize("error, transcript, code", [
    (UnreadableAudio("not audio"), None, "unreadable"),
    (RuntimeError("model crashed"), None, "failed"),
    # Only a decoding failure is an unreadable file
    (ValueError("bad language"), None, "failed"),
    (NotImplementedError(), None, "unsupported"),
    (None, [], "no_speech"),
])
def test_failures_are_reported(fake_import, monkeypatch, error, transcript,
                               code):
    def transcribe_audio(*args):
        if error:
            raise error
        return transcript

    monkeypatch.setattr(server, "current_language", "en")
    monkeypatch.setattr(server, "transcribe_audio", transcribe_audio)
    assert post_audio()[1] == [{"error": code}]
    assert server.audio_importing is False


def test_no_import_while_recording(fake_import, monkeypatch):
    monkeypatch.setattr(server, "active_inference_sessions", {object()})
    response = TestClient(server.app).post(
        "/document-text", params={"name": "visit.wav"}, content=b"audio")
    assert response.status_code == 409


def test_no_settings_change_while_importing(fake_import, monkeypatch):
    monkeypatch.setattr(server, "audio_importing", True)
    response = TestClient(server.app).post("/settings", json={})
    assert response.status_code == 409


def test_speech_translation_mode_translates_text_with_madlad(monkeypatch):
    created = []
    monkeypatch.setattr(server, "text_backend", lambda mode, backend: None)
    monkeypatch.setattr(server, "create_translator",
                        lambda backend, **kwargs: created.append(backend))
    server.import_translator()
    assert created == ["madlad"]


def test_failed_translation_keeps_the_transcript(fake_import, monkeypatch):
    class Broken:
        async def translate(self, *args, **kwargs):
            raise RuntimeError("translator down")

    monkeypatch.setattr(server, "current_language", "ts")
    monkeypatch.setattr(server, "import_translator", lambda: Broken())
    result = post_audio()[1][-1]
    assert result["translation_failed"] is True
    assert result["text"] == result["original_text"] == \
        "Ndzi khohlola. Ndza vabya."


def test_untranslated_text_is_a_failed_translation(fake_import, monkeypatch):
    # Translators return their input when they fail
    class Unchanged:
        async def translate(self, text, *args, **kwargs):
            return text

    monkeypatch.setattr(server, "current_language", "ts")
    monkeypatch.setattr(server, "import_translator", lambda: Unchanged())
    assert post_audio()[1][-1]["translation_failed"] is True
    response = TestClient(server.app).post(
        "/translate-text", json={"text": "Ndzi khohlola.", "language": "ts"})
    assert response.status_code == 503


def test_corrected_transcript_is_retranslated_in_sentences(fake_import):
    response = TestClient(server.app).post("/translate-text", json={
        "text": "Ndzi khohlola.\nNdza vabya.", "language": "ts"})
    assert response.json() == {"text": "EN(Ndzi khohlola.) EN(Ndza vabya.)"}
    assert fake_import[0].batches == ["Ndzi khohlola.", "Ndza vabya."]


def test_failed_retranslation_is_reported(fake_import, monkeypatch):
    class Broken:
        async def translate(self, *args, **kwargs):
            raise RuntimeError("translator down")

    monkeypatch.setattr(server, "import_translator", lambda: Broken())
    response = TestClient(server.app).post(
        "/translate-text", json={"text": "Ndzi khohlola.", "language": "ts"})
    assert response.status_code == 503
