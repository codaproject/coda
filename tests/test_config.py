"""Tests for the unified Dynaconf-backed configuration (coda.config)."""

import os
from pathlib import Path

import pytest
import yaml

from coda.config import CONFIG_DIR, _settings_files, inference_url, \
    reload_settings, settings, site_profile, usecase_defaults

RAG_PROMPTS = Path(__file__).parents[1] / "src" / "coda" / "grounding" / \
    "rag_grounder" / "prompts"

# CODA_-prefixed env vars that override config values.
CODA_ENV_VARS = (
    "CODA_APP__HOST",
    "CODA_APP__PORT",
    "CODA_APP__TLS",
    "CODA_APP__TLS_DIR",
    "CODA_APP__SETUP_PORT",
    "CODA_APP__UI_LANGUAGE",
    "CODA_APP__ONBOARDING_NOTICE__FILE",
    "CODA_APP__ONBOARDING_NOTICE__VERSION",
    "CODA_INFERENCE__HOST",
    "CODA_INFERENCE__PORT",
    "CODA_INFERENCE__URL",
    "CODA_INFERENCE__LLM__PROVIDER",
    "CODA_INFERENCE__LLM__MODEL",
    "CODA_LLM__OLLAMA__BASE_URL",
    "CODA_KG__URL",
    "CODA_GROUNDER__TYPE",
    "CODA_GROUNDER__RAG__LLM__PROVIDER",
    "CODA_GROUNDER__RAG__LLM__MODEL",
    "CODA_GROUNDER__RAG__RETRIEVER__ONTOLOGY",
    "CODA_GROUNDER__RAG__RERANKER__ENABLED",
    "CODA_GROUNDER__RAG__EXTRACTOR__TYPE",
    "CODA_DIALOGUE__TRANSCRIBER_BACKEND",
    "CODA_DIALOGUE__TRANSCRIBER_MODEL",
    "CODA_DIALOGUE__LANGUAGE",
    "CODA_DIALOGUE__TRANSLATION_MODE",
    "CODA_DIALOGUE__SPEECHMATICS__URL",
    "CODA_DIALOGUE__SPEECHMATICS__MODEL",
    "CODA_STORAGE__ENABLED",
    "CODA_STORAGE__OUTPUT_DIR",
    "CODA_STORAGE__STORE__AUDIO",
    "CODA_LOGGING__LEVEL",
    "CODA_LOGGING__FILE",
)


@pytest.fixture(autouse=True)
def isolate_settings():
    """Reload settings from a clean environment before and after each test.

    ``settings`` is a process-wide singleton, so tests that inject env-var
    overrides must not leak into one another.
    """
    def clean_reload():
        for var in CODA_ENV_VARS:
            os.environ.pop(var, None)
        reload_settings()

    clean_reload()
    yield
    clean_reload()


def test_defaults():
    assert settings.app.host == "0.0.0.0"
    assert settings.app.port == 8000
    assert settings.app.tls is False
    assert settings.app.tls_dir == "certs"
    assert settings.app.setup_port == 8001
    assert settings.app.ui_language == "en"
    assert settings.app.onboarding_notice.file == ""
    assert settings.app.onboarding_notice.version == "default"
    assert settings.inference.host == "0.0.0.0"
    assert settings.inference.port == 5123
    assert settings.inference.llm.provider == "openai"
    assert settings.inference.llm.model == "gpt-5.4-mini"
    assert settings.llm.ollama.base_url == "http://localhost:11434"
    assert settings.kg.url == "bolt://localhost:7687"
    assert settings.grounder.type == "gilda"
    assert settings.grounder.rag.llm.provider == "openai"
    assert settings.grounder.rag.llm.model == "gpt-4o-mini"
    assert settings.grounder.rag.retriever.ontology == "icd10"
    assert settings.grounder.rag.retriever.embedding_model == "all-MiniLM-L6-v2"
    assert settings.grounder.rag.retriever.top_k == 10
    assert settings.grounder.rag.retriever.min_similarity == 0.0
    assert settings.grounder.rag.reranker.enabled is True
    assert settings.grounder.rag.extractor.type == "hunflair"
    assert settings.dialogue.transcriber_backend == "whisper-livekit"
    assert settings.dialogue.transcriber_model == ""
    assert settings.dialogue.language == "en"
    assert settings.translate.backend == "madlad"
    assert settings.dialogue.speechmatics.url == "wss://us.rt.speechmatics.com/v2/"
    assert settings.dialogue.speechmatics.model == "enhanced"
    assert settings.storage.enabled is False
    assert settings.storage.output_dir == ""
    assert settings.storage.store.audio is False
    assert settings.storage.store.transcripts is True
    assert settings.logging.level == "INFO"
    assert settings.logging.file == ""


def test_types_are_coerced():
    assert isinstance(settings.app.port, int)
    assert isinstance(settings.app.setup_port, int)
    assert isinstance(settings.app.tls, bool)
    assert isinstance(settings.inference.port, int)
    assert isinstance(settings.grounder.rag.retriever.top_k, int)
    assert isinstance(settings.grounder.rag.retriever.min_similarity, float)
    assert isinstance(settings.grounder.rag.reranker.enabled, bool)


def test_onboarding_notice_version_stays_a_string(monkeypatch):
    # Dynaconf infers types from env-var text, so a date-shaped consent version
    # would arrive as a datetime.date and break the JSON-encoded version that
    # the onboarding page embeds.
    monkeypatch.setenv("CODA_APP__ONBOARDING_NOTICE__VERSION", "2026-08-06")
    reload_settings()
    assert settings.app.onboarding_notice.version == "2026-08-06"
    assert isinstance(settings.app.onboarding_notice.version, str)


def test_tls_settings_follow_env(monkeypatch):
    monkeypatch.setenv("CODA_APP__TLS", "true")
    monkeypatch.setenv("CODA_APP__SETUP_PORT", "9001")
    # A numeric directory must stay text, or the path would be an int.
    monkeypatch.setenv("CODA_APP__TLS_DIR", "8001")
    reload_settings()

    assert settings.app.tls is True
    assert settings.app.setup_port == 9001
    assert isinstance(settings.app.setup_port, int)
    assert settings.app.tls_dir == "8001"
    assert isinstance(settings.app.tls_dir, str)


def test_inference_url_derived_from_host_port():
    assert inference_url() == "http://127.0.0.1:5123"


def test_inference_url_explicit(monkeypatch):
    monkeypatch.setenv("CODA_INFERENCE__URL", "http://inference:5123")
    reload_settings()
    assert inference_url() == "http://inference:5123"


def test_env_var_overrides(monkeypatch):
    monkeypatch.setenv("CODA_APP__PORT", "9000")
    monkeypatch.setenv("CODA_KG__URL", "bolt://kg.internal:7687")
    monkeypatch.setenv("CODA_INFERENCE__LLM__MODEL", "gpt-5.4")
    monkeypatch.setenv("CODA_GROUNDER__RAG__RETRIEVER__ONTOLOGY", "icd11")
    monkeypatch.setenv("CODA_GROUNDER__RAG__RERANKER__ENABLED", "false")
    monkeypatch.setenv(
        "CODA_APP__ONBOARDING_NOTICE__FILE", "/srv/pages/demo_terms.html"
    )
    monkeypatch.setenv("CODA_DIALOGUE__TRANSCRIBER_BACKEND", "indic-conformer")
    monkeypatch.setenv("CODA_DIALOGUE__TRANSCRIBER_MODEL", "ctc")
    monkeypatch.setenv("CODA_DIALOGUE__LANGUAGE", "bn")
    monkeypatch.setenv("CODA_APP__UI_LANGUAGE", "bn")
    reload_settings()

    assert settings.app.port == 9000
    assert isinstance(settings.app.port, int)
    assert settings.kg.url == "bolt://kg.internal:7687"
    assert settings.inference.llm.model == "gpt-5.4"
    assert settings.grounder.rag.retriever.ontology == "icd11"
    assert settings.grounder.rag.reranker.enabled is False
    # A nested override must not clobber the sibling key in the same block.
    assert settings.app.onboarding_notice.file == "/srv/pages/demo_terms.html"
    assert settings.app.onboarding_notice.version == "default"
    assert settings.dialogue.transcriber_backend == "indic-conformer"
    assert settings.dialogue.transcriber_model == "ctc"
    assert settings.dialogue.language == "bn"
    assert settings.app.ui_language == "bn"


def test_secrets_merge_without_clobbering_settings():
    # .secrets.yaml contributes llm.openai.api_key; it must not replace the
    # whole `llm` block (base_url / ollama) defined in settings.yaml.
    assert settings.llm.openai.base_url == ""
    assert settings.llm.ollama.base_url == "http://localhost:11434"


def test_rag_prompts():
    prompts = {path.stem: yaml.safe_load(path.read_text())
               for path in RAG_PROMPTS.glob("*.yaml")}
    assert set(prompts) == {
        "extractor_default",
        "extractor_medcoder",
        "reranker_default",
    }
    extractor = prompts[settings.grounder.rag.extractor.prompt]
    assert "system_prompt" in extractor
    assert "schema" in extractor
    assert settings.grounder.rag.reranker.prompt in prompts
    assert "supporting_evidence_key" in prompts["extractor_medcoder"]
    assert "supporting_evidence_field" not in prompts["extractor_medcoder"]


def test_storage_env_var_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("CODA_STORAGE__ENABLED", "true")
    monkeypatch.setenv("CODA_STORAGE__OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("CODA_STORAGE__STORE__AUDIO", "true")
    monkeypatch.setenv("CODA_LOGGING__LEVEL", "DEBUG")
    reload_settings()
    assert settings.storage.enabled is True
    assert settings.storage.output_dir == str(tmp_path)
    assert settings.storage.store.audio is True
    assert settings.storage.store.transcripts is True
    assert settings.logging.level == "DEBUG"


def test_usecase_defaults(monkeypatch, tmp_path):
    local = tmp_path / "settings.yaml"
    local.write_text("site: kintampo\n")
    monkeypatch.setenv("CODA_SETTINGS_FILE", str(local))
    monkeypatch.setenv("CODA_USECASE", "interview")
    files = _settings_files()
    assert files.index(str(usecase_defaults("interview"))) \
        < files.index(str(site_profile("kintampo", "interview")))


def test_restricted_models_of_question_sites():
    model = settings.inference.question_answer_model.split(":")[0]
    for path in (CONFIG_DIR / "sites").glob("*.yaml"):
        profile = yaml.safe_load(path.read_text())
        restricted = profile.get("restricted_models", [])
        selection = profile["inference"].get("question_selection", "llm")
        assert (f"gyorilab/{model}" in restricted) == (selection != "llm")
