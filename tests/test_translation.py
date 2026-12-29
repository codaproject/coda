import pytest

from coda.translate import create_translator, text_backend
from coda.translate.ct2 import MAX_LENGTH_RATIO, CTranslate2Translator
from coda.translate.sentences import SentenceBuffer


def test_sentence_buffer_waits_for_sentence_end():
    buf = SentenceBuffer()
    buf.add("Meu filho tinha", "a", 1.0)
    assert not buf.ready
    buf.add("um ano.", "b", 2.0)
    assert buf.ready
    assert buf.take() == ("Meu filho tinha um ano.", ["a", "b"], 1.0)
    assert buf.take() is None


def test_sentence_buffer_ellipsis_and_word_cap():
    buf = SentenceBuffer(max_words=5)
    buf.add("Na última noite...", "a", 1.0)
    assert not buf.ready
    buf.add("respiração muito rápida", "b", 2.0)
    assert buf.ready


def test_sentence_buffer_bengali_danda():
    buf = SentenceBuffer()
    buf.add("আমার ছেলের বয়স ছিল এক বছর।", "a", 1.0)
    assert buf.ready


def test_nllb_languages():
    assert CTranslate2Translator.normalize_language("ts") == "tso_Latn"
    assert CTranslate2Translator.normalize_language("tw") == "twi_Latn"
    assert CTranslate2Translator.normalize_language("bn") == "ben_Beng"
    assert CTranslate2Translator.normalize_language("xx") is None


def test_nllb_decoding_guards_against_loops(monkeypatch):
    calls = {}

    class Tokenizer:
        def encode(self, text):
            return list(range(len(text.split())))

        def convert_ids_to_tokens(self, ids):
            return [str(i) for i in ids]

        def convert_tokens_to_ids(self, tokens):
            return tokens

        def decode(self, ids):
            return " ".join(ids)

    class Result:
        hypotheses = [["eng_Latn", "ok"]]

    class Translator:
        def translate_batch(self, tokens, **kwargs):
            calls.update(kwargs)
            return [Result() for _ in tokens]

    tr = CTranslate2Translator()
    monkeypatch.setattr(tr, "load", lambda: (Translator(), Tokenizer()))
    assert tr._translate("one two. three four five six", "tso_Latn") == "ok ok"
    assert calls["repetition_penalty"] > 1
    assert calls["disable_unk"]
    # Cap set by the longest sentence, 4 tokens
    assert calls["max_decoding_length"] == int(MAX_LENGTH_RATIO * 4) + 10


def test_unknown_translator():
    with pytest.raises(ValueError):
        create_translator("nope")
    with pytest.raises(ValueError):
        create_translator("madlad", model="nope")


def test_text_backend():
    assert text_backend("madlad", "indic-conformer") == "madlad"
    assert text_backend("whisper_translate", "whisper") is None
    assert text_backend("whisper_translate", "whisper-livekit") == "madlad"
