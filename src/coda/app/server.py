"""
Real-time Voice Transcription Server using OpenAI Whisper
Requirements:
    pip install fastapi uvicorn websockets whisper numpy scipy

To run:
    python server.py
"""

import asyncio
import html
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, \
    WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, \
    StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from coda import __version__, get_commit, get_version_label
from coda.app.documents import OcrUnavailable, UnreadableAudio, \
    document_text, is_audio, transcribe_audio
from coda.app.pages import router as pages_router
from coda.app.storage import CaseRecorder, case_audio_path, case_revision, \
    case_sources, cases_browsable, cases_root, create_case, find_case, \
    list_cases, load_case, save_metadata, storage_enabled, \
    storage_keeps_audio, storage_keeps_notes
from coda.app.onboarding_notice import (
    load_onboarding_notice_html,
    render_onboarding_notice,
)
from coda.dialogue import (
    Transcriber,
    StreamingTranscriber,
    TRANSCRIBER_BACKENDS,
    create_transcriber,
    get_transcriber_models,
    get_transcriber_languages,
    language_transcriber,
)
from coda.inference.streaming import (
    INFERENCE_MAX_WAIT_S,
    INFERENCE_MIN_WORDS,
    StreamingInferenceBuffer,
)
from coda.grounding.gilda_grounder import GildaGrounder
from coda.grounding.rag_grounder import RagGrounder
from coda.translate import (
    TRANSLATOR_BACKENDS,
    create_translator,
    get_translator_models,
    text_backend,
)
from coda.translate.sentences import (
    TRANSLATION_MAX_WAIT_S,
    SentenceBuffer,
)
from coda.config import settings, inference_url
from coda.metadata import Metadata

app = FastAPI()

# HTTP client for inference agent
INFERENCE_URL = inference_url()
inference_client = httpx.AsyncClient(base_url=INFERENCE_URL, timeout=120.0)

logger = logging.getLogger(__name__)

# One second of 16 kHz s16le silence, fed to a streaming transcriber at pause so
# it commits the words still in its buffer instead of holding them until resume
PAUSE_SILENCE_BYTES = 32000

# How long adding to a case waits for the connection that last recorded it to
# finish closing it
CASE_RELEASE_WAIT_S = 5.0
# WebSocket close code sent when a recording is refused
RECORDING_REFUSED_CLOSE_CODE = 4409
# Why a recording is refused, by the reason sent to the client
RECORDING_REFUSALS = {
    "in_use": "This case is being recorded elsewhere",
    "clinical_note": "This case was inferred from clinical notes",
    "busy": "The server is recording as many interviews as it allows",
    "changed": "This case was changed elsewhere",
}

here = os.path.dirname(os.path.abspath(__file__))
templates_dir = os.path.join(here, "templates")
static_dir = os.path.join(here, "static")

# Server-level settings
current_language = settings.dialogue.language
current_transcriber_backend = settings.dialogue.transcriber_backend


def _default_model_for(backend: str):
    """The backend's default model, or None if the backend can't be loaded."""
    try:
        return get_transcriber_models(backend)["default_model"]
    except Exception as e:
        logger.warning("Transcriber backend %r unavailable: %s", backend, e)
        return None


def language_transcriber_with_model(language):
    """Return the transcriber backend and model for a language."""
    backend, model = language_transcriber(language)
    return backend, model or _default_model_for(backend)


current_transcriber_model = settings.dialogue.transcriber_model \
    or _default_model_for(current_transcriber_backend)
if settings.dialogue.language_transcribers:
    current_transcriber_backend, current_transcriber_model = \
        language_transcriber_with_model(current_language)
translation_llm = settings.translate.llm if settings.translate.llm.provider \
    else settings.inference.llm
current_llm_provider = translation_llm.provider
current_llm_model = translation_llm.model
current_grounder = settings.grounder.type
# RAG grounder settings, applied to the grounder via RagGrounder.update_config
rag_config = {
    "provider": settings.grounder.rag.llm.provider,
    "model": settings.grounder.rag.llm.model,
    "ontology": settings.grounder.rag.retriever.ontology,
    "use_reranker": settings.grounder.rag.reranker.enabled,
    "extractor_type": settings.grounder.rag.extractor.type,
}
# How non-English transcripts reach English, see coda.translate for the
# available backends.
translation_mode = settings.translate.backend


def text_translator_backend() -> str:
    """The backend that translates transcript text for the current mode.

    When the transcriber translates speech itself this is the speech backend,
    which offers no models.
    """
    return text_backend(translation_mode, current_transcriber_backend) \
        or translation_mode


def _default_translation_model_for(backend: str):
    """The backend's default model, or None if the backend can't be loaded."""
    try:
        return get_translator_models(backend)["default_model"]
    except Exception as e:
        logger.warning("Translator backend %r unavailable: %s", backend, e)
        return None


current_translation_model = settings.translate.model or \
    _default_translation_model_for(text_translator_backend())
transcriber: Transcriber
# Highest CODA-NNN number handed out or typed
last_issued_case_number = 0
# Set while /settings swaps the models, when no recording may start
settings_changing = False
# Set while an audio file is transcribed, when no recording may start
audio_importing = False
active_inference_sessions: set["InferenceSessionCoordinator"] = set()


class SettingsRequest(BaseModel):
    language: Optional[str] = None
    transcriber_backend: Optional[str] = None
    transcriber_model: Optional[str] = None
    grounder: Optional[str] = None
    rag_provider: Optional[str] = None
    rag_model: Optional[str] = None
    rag_ontology: Optional[str] = None
    rag_use_reranker: Optional[bool] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    translation_mode: Optional[str] = None
    translation_model: Optional[str] = None


@dataclass
class PendingInferenceChunk:
    chunk_id: str
    timestamp: float
    text: str
    annotations: list
    queued_at: float = field(default_factory=time.perf_counter)
    # The transcript edit this inference follows, if any
    edit_id: str | None = None


@dataclass
class CoalescedInferenceBatch:
    chunk_id: str
    timestamp: float
    text: str
    annotations: list
    queued_at: float
    chunk_count: int
    seed: str | None = None
    edit_id: str | None = None


class InferenceSessionCoordinator:
    """Per-WebSocket inference scheduler with request coalescing."""

    def __init__(self, websocket: WebSocket, session_id: str | None = None):
        self.websocket = websocket
        self.session_id = session_id or str(uuid.uuid4())
        self.generation = 0
        self._lock = asyncio.Lock()
        self._pending: list[PendingInferenceChunk] = []
        self._drain_task: asyncio.Task | None = None
        self.recorder: CaseRecorder | None = None
        # While the client has paused recording, no new inference starts
        self.paused = False
        # Transcript recorded before this connection, sent ahead of the first
        # inference so the agent starts from the whole interview
        self.seed: str | None = None
        # Committed text accumulating toward the next inference. Streaming
        # backends use INFERENCE_MIN_WORDS, chunked backends emit whole chunks
        # and infer per chunk (min_words=0).
        self.buffer = StreamingInferenceBuffer(
            min_words=INFERENCE_MIN_WORDS
            if isinstance(transcriber, StreamingTranscriber) else 0)
        # (chunk_id, text, annotations) of each chunk committed on this
        # connection
        self.committed = []
        # Case metadata, forwarded to the inference agent with every request
        self.metadata = Metadata()
        # Person using the app, saved with the case but never sent to the
        # inference agent
        self.user = {}
        # Set once the connection closes, after which no case starts
        self.closing = False
        # Counts resets, so that text from before one is not added after it
        self.resets = 0

    def set_profile(self, metadata: dict | None, user: dict | None):
        """Set the case metadata and the person using the app."""
        self.metadata = Metadata.from_dict(metadata)
        self.user = parse_user(user)

    async def start_case(self):
        """Begin recording a new case for the current generation, if enabled."""
        if not storage_enabled():
            return
        run_info = await _run_info()
        if not self.closing:
            self._record_to(CaseRecorder(self.session_id, self.generation,
                                         run_info,
                                         metadata=self.metadata.to_dict()))

    async def continue_case(self, case_id: str,
                            revision: int | None = None) -> str | None:
        """Record into a stored case, or a new case if there is no such case.

        With ``revision``, the case must still be at that revision. Returns
        the reason the case cannot be continued, a key of
        ``RECORDING_REFUSALS``, or None once recording into it.
        """
        if not storage_enabled():
            return None
        run_info = await _run_info()
        await _wait_for_case_release(case_id)
        # No await from here on, so no other connection can take the case
        # meanwhile
        if case_id in _recording_case_ids():
            return "in_use"
        if find_case(case_id) is None:
            logger.warning("No stored case %s to continue, starting a new one",
                           case_id)
            case_id = None
        elif "clinical_note" in case_sources(case_id):
            return "clinical_note"
        elif case_changed(case_id, revision):
            return "changed"
        self._record_to(CaseRecorder(self.session_id, self.generation,
                                     run_info, case_id=case_id,
                                     metadata=self.metadata.to_dict()))
        return None

    def _record_to(self, recorder: CaseRecorder):
        self.end_case()
        self.recorder = recorder
        logger.info("Recording case %s to %s", recorder.case_id,
                    recorder.case_dir)

    def end_case(self):
        if self.recorder is not None:
            self.recorder.close(self.metadata.to_dict(), self.user)
            logger.info("Closed case %s", self.recorder.case_id)
            self.recorder = None

    async def enqueue(self, chunk_id: str, timestamp: float, text: str,
                      annotations: list):
        if not text:
            return
        async with self._lock:
            self._pending.append(PendingInferenceChunk(
                chunk_id=chunk_id,
                timestamp=timestamp,
                text=text,
                annotations=list(annotations),
            ))
            if self._drain_task is None or self._drain_task.done():
                self._drain_task = asyncio.create_task(self._drain_loop())

    async def invalidate(self, reason: str):
        if reason == "disconnect":
            self.closing = True
        async with self._lock:
            dropped = len(self._pending)
            old_generation = self.generation
            self.generation += 1
            self._pending.clear()
            self.seed = None
            self.resets += 1
            self.buffer.take()
            self.committed = []
        logger.info(
            "Invalidated inference session %s generation %d (%s, cleared %d buffered chunk(s))",
            self.session_id, old_generation, reason, dropped
        )
        if reason == "disconnect":
            # Release the case before the reset round trip, so that it can be
            # continued straight away
            self.end_case()
        await _reset_inference_session(self.session_id, old_generation)
        if reason != "disconnect":
            await self.start_case()
            await _ws_send_safe(self.websocket, self.session_message())

    async def restart(self, transcript, annotations, shown_through, edit_id):
        """Infer anew in a new generation of the same case.

        The new generation starts from ``transcript`` and its ``annotations``,
        followed by the chunks committed after chunk ``shown_through``, as
        those were not shown yet. Its inference is stored with ``edit_id``.
        """
        async with self._lock:
            ids = [cid for cid, _, _ in self.committed]
            start = ids.index(shown_through) + 1 if shown_through in ids else 0
            unshown = self.committed[start:]
            old_generation = self.generation
            self.generation += 1
            self.seed = transcript
            self.buffer.take()
            self._pending = [PendingInferenceChunk(
                chunk_id=edit_id, timestamp=time.time(),
                text=" ".join(text for _, text, _ in unshown),
                annotations=[*annotations,
                             *(ann for _, _, anns in unshown for ann in anns)],
                edit_id=edit_id)]
            if self._drain_task is None or self._drain_task.done():
                self._drain_task = asyncio.create_task(self._drain_loop())
        logger.info("Restarted inference session %s at generation %d",
                    self.session_id, self.generation)
        await _reset_inference_session(self.session_id, old_generation)
        await _ws_send_safe(self.websocket, self.session_message())

    def session_message(self) -> dict:
        """Tells the client which session, generation and case it is on."""
        return {
            "type": "session",
            "session_id": self.session_id,
            "session_generation": self.generation,
            "case_id": self.recorder.case_id
            if self.recorder is not None else None,
            "revision": self.recorder.revision
            if self.recorder is not None else None,
        }

    async def wait_for_idle(self):
        task = None
        async with self._lock:
            task = self._drain_task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def _drain_loop(self):
        while True:
            async with self._lock:
                request_generation = self.generation
                batch = self._take_pending_batch_locked()
                if batch is None:
                    self._drain_task = None
                    return
            buffer_wait_s = time.perf_counter() - batch.queued_at
            logger.info(
                "Dispatching inference batch for session %s generation %d: chunks=%d text_chars=%d buffer_wait=%.2fs latest_chunk=%s",
                self.session_id, request_generation, batch.chunk_count,
                len(batch.text), buffer_wait_s, batch.chunk_id
            )
            await process_inference(
                self,
                request_generation=request_generation,
                batch=batch,
                buffer_wait_s=buffer_wait_s,
            )

    def _take_pending_batch_locked(self) -> CoalescedInferenceBatch | None:
        if not self._pending:
            return None
        chunks = self._pending
        self._pending = []
        newest = chunks[-1]
        seed, self.seed = self.seed, None
        texts = [chunk.text for chunk in chunks if chunk.text]
        if seed:
            texts.insert(0, seed)
        annotations = [
            ann
            for chunk in chunks
            for ann in chunk.annotations
        ]
        return CoalescedInferenceBatch(
            chunk_id=newest.chunk_id,
            timestamp=newest.timestamp,
            text=" ".join(texts),
            annotations=annotations,
            queued_at=chunks[0].queued_at,
            chunk_count=len(chunks),
            seed=seed,
            edit_id=next((c.edit_id for c in chunks if c.edit_id), None),
        )

    async def restore_seed(self, generation: int, seed: str):
        """Send the seed with the next batch, as the request carrying it never
        reached the inference agent."""
        async with self._lock:
            if self.generation == generation and self.seed is None:
                self.seed = seed

    async def is_current_generation(self, generation: int) -> bool:
        async with self._lock:
            return self.generation == generation


class ResetRequest(BaseModel):
    session_id: str
    session_generation: Optional[int] = None


class ClinicalNote(BaseModel):
    filename: str
    # English text, which inference reads
    text: str
    # Transcript of an imported recording in its own language, if translated
    original_text: str | None = None
    # Transcribed from an audio file
    transcribed: bool = False
    # Language spoken and speech model used, for a transcribed note
    language: str | None = None
    transcriber_backend: str | None = None
    transcriber_model: str | None = None
    # Whether ``text`` is still in that language
    translation_failed: bool = False


class ClinicalNotesRequest(BaseModel):
    notes: list[ClinicalNote]
    # The stored case on screen, which the inference joins
    case_id: str | None = None
    # The revision of that case on screen
    revision: int | None = None
    metadata: dict | None = None
    user: dict | None = None


def case_changed(case_id: str, revision: int | None) -> bool:
    """Return whether a stored case has moved on from ``revision``.

    Without a revision the client has not seen the case as stored, so any
    stored case has moved on.
    """
    current = case_revision(case_id)
    return current is not None and current != revision


def parse_user(user: dict | None) -> dict:
    """Return the name and ID of the person using the app."""
    if not user:
        return {}
    return {"name": user.get("name", ""), "id": user.get("id", "")}


def get_language_name(code: str) -> str:
    backend = recording_model(code)[0]
    return get_transcriber_languages(backend).get(code, code)


def create_grounder(grounder_name: str):
    if grounder_name == "rag":
        grounder = RagGrounder()
        grounder.update_config(**rag_config)
        return grounder
    return GildaGrounder()


grounder = create_grounder(current_grounder)
transcriber = create_transcriber(
    current_transcriber_backend, model=current_transcriber_model,
    language=current_language
)
if transcriber.normalize_language(current_language) is None:
    # A backend that can't do the configured language returns empty text for
    # every chunk.
    logger.warning(
        "Transcriber backend %r does not support language %r",
        current_transcriber_backend,
        current_language,
    )


def current_translator():
    """Return the text translator for the current backend and model."""
    backend = text_translator_backend()
    # The LLM backend uses the app's own provider and model, other backends
    # carry a model selected from their own list.
    options = ({"provider": current_llm_provider, "model": current_llm_model}
               if backend == "llm" else {"model": current_translation_model})
    return create_translator(backend, **options)


# Load the translation model up front so the first sentence isn't delayed
if current_language != "en" and \
        text_backend(translation_mode, current_transcriber_backend):
    current_translator().load()


async def translate_text(text: str, source_language: str) -> str:
    """Translate text to English, or return it unchanged if that fails."""
    try:
        translator = current_translator()
    except Exception as e:
        logger.error(f"Translator unavailable: {e}")
        return text
    return await translator.translate(
        text, source_language, language_name=get_language_name(source_language))


async def _flush_sentence(inference_session: InferenceSessionCoordinator,
                          batch, resets):
    """Translate one buffered sentence and patch it onto the chunks it spans.

    Returns (chunk_id, timestamp, english_text, annotations) for inference,
    or None if the session was reset since its ``resets``.
    """
    original_text, chunk_ids, timestamp = batch
    anchor = chunk_ids[0]

    translation_start = time.perf_counter()
    english_text = await translate_text(original_text, current_language)
    translation_s = time.perf_counter() - translation_start

    annotations = []
    grounding_s = 0.0
    if english_text:
        grounding_start = time.perf_counter()
        annotations = await asyncio.to_thread(grounder.annotate, english_text)
        grounding_s = time.perf_counter() - grounding_start

    if inference_session.resets != resets:
        return None
    recorder = inference_session.recorder
    if recorder is not None:
        recorder.write_chunk(
            anchor, timestamp, english_text, annotations,
            timings={"translate_s": round(translation_s, 3),
                     "ground_s": round(grounding_s, 3)},
            original_text=original_text,
            original_language=current_language,
        )

    await _ws_send_safe(inference_session.websocket, {
        "type": "transcript_update",
        "chunk_id": anchor,
        "chunk_ids": chunk_ids,
        "timestamp": timestamp,
        "transcript": english_text,
        "annotations": display_annotations(annotations),
        "original_transcript": original_text,
        "original_language": current_language,
    })
    logger.info(
        "Sentence %s spanning %d chunks in %.2fs (translate=%.2fs ground=%.2fs "
        "text_chars=%d annotations=%d)",
        anchor, len(chunk_ids), translation_s + grounding_s, translation_s,
        grounding_s, len(english_text), len(annotations)
    )
    logger.debug(f"Sentence {anchor}: {english_text}")
    return anchor, timestamp, english_text, annotations


def display_annotations(annotations):
    """Return the fields the UI highlights for grounded annotations."""
    return [
        {
            "text": ann.text,
            "start": ann.start,
            "end": ann.end,
            "curie": ann.matches[0].term.get_curie(),
            "name": ann.matches[0].term.entry_name,
        }
        for ann in annotations or []
    ]


async def _ws_send_safe(websocket: WebSocket, data: dict):
    """Send JSON over WebSocket, silently ignoring disconnected clients."""
    try:
        await websocket.send_json(data)
    except (WebSocketDisconnect, RuntimeError):
        pass


async def _reset_inference_session(session_id: str, generation: int):
    try:
        resp = await inference_client.post("/reset", json={
            "session_id": session_id,
            "session_generation": generation,
        })
        resp.raise_for_status()
        logger.info(
            "Inference agent reset for session %s generation %s",
            session_id, generation
        )
    except Exception as e:
        logger.warning(
            "Could not reset inference session %s generation %s: %s",
            session_id, generation, e
        )


async def _run_info() -> dict:
    """Settings and model versions in effect, recorded with each case."""
    try:
        resp = await inference_client.get("/info", timeout=5.0)
        resp.raise_for_status()
        inference_info = resp.json()
    except Exception as e:
        logger.warning("Could not fetch inference service info: %s", e)
        inference_info = None
    return {
        "site": settings.site,
        "usecase": settings.usecase,
        "language": current_language,
        "translation_mode": translation_mode,
        "transcriber_backend": current_transcriber_backend,
        "transcriber_model": current_transcriber_model,
        "grounder": current_grounder,
        "rag": rag_config if current_grounder == "rag" else None,
        "translation_llm": {"provider": current_llm_provider,
                            "model": current_llm_model},
        "inference": inference_info,
    }


async def process_inference(
    session: InferenceSessionCoordinator,
    request_generation: int,
    batch: CoalescedInferenceBatch,
    buffer_wait_s: float,
):
    """Process inference in background and send results via HTTP."""
    started = time.perf_counter()
    try:
        # Send request to inference agent
        request = {
            "chunk_id": batch.chunk_id,
            "timestamp": batch.timestamp,
            "text": batch.text,
            "annotations": [a.to_json() for a in batch.annotations],
            "metadata": session.metadata.to_dict(),
            "session_id": session.session_id,
            "session_generation": request_generation,
        }
        response = await inference_client.post("/infer", json=request)
        response.raise_for_status()
        result = response.json()
        infer_s = time.perf_counter() - started
        result["timings"] = {
            **result.get("timings", {}),
            "request_s": round(infer_s, 3),
            "buffer_wait_s": round(buffer_wait_s, 3),
        }

        if not await session.is_current_generation(request_generation):
            logger.info(
                "Discarded stale inference result for session %s generation %d after %.2fs",
                session.session_id, request_generation, infer_s
            )
            return

        if session.recorder is not None:
            session.recorder.write_inference(request, result,
                                             shown_at=time.time(),
                                             edit_id=batch.edit_id)
        # Send inference result to client
        await _ws_send_safe(session.websocket, {"type": "inference", **result})
        # Log top cause
        causes = result.get('causes', {})
        if causes:
            top_curie = max(causes.items(), key=lambda x: x[1]['score'])[0]
            top_cause_name = causes[top_curie]['name']
            top_score = causes[top_curie]['score']
            logger.debug("Top cause for %s: %s (%s, score=%.2f)",
                         batch.chunk_id, top_cause_name, top_curie, top_score)
        logger.info(
            "Inference result for %s in %.2fs: %d causes (chunks=%d, text_chars=%d, wait=%.2fs)",
            batch.chunk_id, infer_s, len(causes), batch.chunk_count,
            len(batch.text), buffer_wait_s
        )

    except httpx.TimeoutException:
        logger.error("Inference timeout for chunk %s after %.2fs",
                     batch.chunk_id, time.perf_counter() - started)
        if await session.is_current_generation(request_generation):
            await _ws_send_safe(session.websocket, {
                "type": "error", "chunk_id": batch.chunk_id,
                "error": "Inference timeout"
            })
    except httpx.ConnectError:
        logger.error("Cannot connect to inference agent for chunk %s after %.2fs",
                     batch.chunk_id, time.perf_counter() - started)
        if batch.seed:
            await session.restore_seed(request_generation, batch.seed)
        if await session.is_current_generation(request_generation):
            await _ws_send_safe(session.websocket, {
                "type": "error", "chunk_id": batch.chunk_id,
                "error": "Inference agent unavailable"
            })
    except Exception as e:
        logger.error("Inference error for chunk %s after %.2fs: %s",
                     batch.chunk_id, time.perf_counter() - started, e, exc_info=True)
        if await session.is_current_generation(request_generation):
            await _ws_send_safe(session.websocket, {
                "type": "error", "chunk_id": batch.chunk_id,
                "error": str(e)
            })


@app.get("/languages")
async def get_languages():
    """Get supported languages for the active transcription backend.

    With speech models per language, those of the profile's backend and of
    the languages with their own model.
    """
    transcribers = settings.dialogue.language_transcribers
    if transcribers:
        names = get_transcriber_languages(
            settings.dialogue.transcriber_backend)
        for language in transcribers:
            backend = language_transcriber(language)[0]
            names[language] = get_transcriber_languages(backend).get(
                language, language)
    else:
        names = get_transcriber_languages(current_transcriber_backend)
    # Sorted by name, with English and the profile's languages first
    site = {settings.dialogue.language, *transcribers}
    return [{"code": code, "name": name} for code, name in sorted(
        names.items(),
        key=lambda x: (x[0] != "en", x[0] not in site, x[1]))]


@app.get("/run_info")
async def get_run_info() -> dict:
    """Settings and model versions a recording started now would use."""
    return await _run_info()


@app.get("/settings")
async def get_settings(request: Request):
    """Get current server settings."""
    return {
        "language": current_language,
        "storage_enabled": storage_enabled(),
        "cases_browsable": cases_browsable(_client_host(request)),
        "storage_audio": storage_keeps_audio(),
        "storage_notes": storage_keeps_notes(),
        "transcriber_backend": current_transcriber_backend,
        "transcriber_model": current_transcriber_model,
        "grounder": current_grounder,
        "rag_provider": rag_config["provider"],
        "rag_model": rag_config["model"],
        "rag_ontology": rag_config["ontology"],
        "rag_use_reranker": rag_config["use_reranker"],
        "llm_provider": current_llm_provider,
        "llm_model": current_llm_model,
        "translation_mode": translation_mode,
        "server_settings_locked": settings.app.get("lock_server_settings", False),
        "translation_model": current_translation_model,
    }


@app.get("/translator_backends")
async def get_translator_backends():
    """List selectable translation backends for the settings UI."""
    return {"backends": list(TRANSLATOR_BACKENDS)}


@app.get("/translator_backends/{backend}")
async def get_translator_backend_models(backend: str):
    """Return one backend's selectable models, loaded on demand.

    The backend is imported only here; if its dependencies aren't installed the
    response reports it as unavailable so the UI can warn instead of failing.
    """
    if backend not in TRANSLATOR_BACKENDS:
        raise HTTPException(status_code=404,
                            detail=f"Unknown backend {backend!r}")
    try:
        info = await asyncio.to_thread(get_translator_models, backend)
    except Exception as e:
        logger.warning("Translator backend %r unavailable: %s", backend, e)
        return {"backend": backend, "available": False, "error": str(e)}
    return {"backend": backend, "available": True, **info}


CASE_NUMBER = re.compile(r"CODA-(\d+)", re.IGNORECASE)


def _stored_case_ids() -> list[str]:
    """Return the case IDs in the profiles of the stored cases."""
    case_ids = []
    for path in cases_root().glob("*/manifest.json"):
        try:
            metadata = json.loads(path.read_text()).get("metadata") or {}
        except ValueError:
            continue
        if metadata.get("case_id"):
            case_ids.append(metadata["case_id"])
    return case_ids


def _case_id_taken(case_id):
    """Return whether a stored case already has the case ID."""
    stored = {c.strip().lower() for c in _stored_case_ids()}
    return case_id.strip().lower() in stored


def _held_case_number_path():
    return cases_root() / "last_case_number"


def _hold_case_number(number: int):
    """Raise the highest CODA-NNN number held to ``number``, kept in the
    cases folder when cases are stored."""
    global last_issued_case_number
    last_issued_case_number = max(last_issued_case_number, number)
    if storage_enabled():
        path = _held_case_number_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(last_issued_case_number))


@app.get("/next-case-id")
async def next_case_id():
    """Return CODA-NNN, one past the highest such case ID saved or held."""
    numbers = [last_issued_case_number]
    try:
        numbers.append(int(_held_case_number_path().read_text()))
    except (OSError, ValueError):
        pass
    for case_id in _stored_case_ids():
        match = CASE_NUMBER.fullmatch(case_id.strip())
        if match:
            numbers.append(int(match[1]))
    _hold_case_number(max(numbers) + 1)
    return {"case_id": f"CODA-{last_issued_case_number:03d}"}


class CaseIdRequest(BaseModel):
    case_id: str


@app.post("/case-ids")
async def hold_case_id(req: CaseIdRequest):
    """Hold the number of a typed case ID, so that it is not handed out, and
    return whether a stored case already has the ID."""
    case_id = req.case_id.strip()
    match = CASE_NUMBER.fullmatch(case_id)
    if match:
        _hold_case_number(int(match[1]))
    return {"taken": _case_id_taken(case_id)}


@app.get("/transcriber_backends")
async def get_transcriber_backends():
    """List selectable transcription backends for the settings UI."""
    return {"backends": list(TRANSCRIBER_BACKENDS)}


@app.get("/transcriber_backends/{backend}")
async def get_transcriber_backend_models(backend: str):
    """Return one backend's selectable models, loaded on demand.

    The backend is imported only here; if its dependencies aren't installed the
    response reports it as unavailable so the UI can warn instead of failing.
    """
    if backend not in TRANSCRIBER_BACKENDS:
        raise HTTPException(status_code=404,
                            detail=f"Unknown backend {backend!r}")
    try:
        info = await asyncio.to_thread(get_transcriber_models, backend)
    except Exception as e:
        logger.warning("Transcriber backend %r unavailable: %s", backend, e)
        return {"backend": backend, "available": False, "error": str(e)}
    return {"backend": backend, "available": True, **info}


@app.post("/settings")
async def update_settings(req: SettingsRequest, request: Request):
    """Update server settings, unless an interview is being recorded."""
    global settings_changing
    if settings.app.get("lock_server_settings", False):
        raise HTTPException(status_code=403, detail="Server settings are locked")
    if active_inference_sessions or settings_changing or audio_importing:
        raise HTTPException(status_code=409, detail="recording")
    settings_changing = True
    try:
        applied = await _apply_settings(req)
    finally:
        settings_changing = False
    return {**applied,
            "cases_browsable": cases_browsable(_client_host(request))}


async def _apply_settings(req: SettingsRequest):
    """Apply the settings given in ``req``."""
    global current_language, transcriber, grounder
    global current_transcriber_model, current_llm_provider, current_llm_model
    global translation_mode, current_translation_model
    global current_grounder, current_transcriber_backend
    grounder_changed = False
    transcriber_changed = False
    prev_backend = current_transcriber_backend
    prev_model = current_transcriber_model
    prev_language = current_language
    prev_grounder = current_grounder
    if req.language is not None and req.language != current_language:
        current_language = req.language
        transcriber_changed = transcriber.LANGUAGE_AT_BUILD
        logger.info(f"Language set to: {current_language}")
        if settings.dialogue.language_transcribers:
            backend, model = await asyncio.to_thread(
                language_transcriber_with_model, current_language)
            if (backend, model) != (current_transcriber_backend,
                                    current_transcriber_model):
                current_transcriber_backend = backend
                current_transcriber_model = model
                transcriber_changed = True
    if req.grounder is not None:
        grounder_name = req.grounder.strip().lower()
        if grounder_name not in {"gilda", "rag"}:
            grounder_name = "gilda"
        if grounder_name != current_grounder:
            current_grounder = grounder_name
            grounder_changed = True
            logger.info(f"Grounder set to: {current_grounder}")
    rag_updated = False
    if req.rag_provider is not None:
        rag_config["provider"] = req.rag_provider
        rag_updated = True
    if req.rag_model is not None:
        rag_config["model"] = req.rag_model
        rag_updated = True
    if req.rag_ontology is not None:
        rag_config["ontology"] = req.rag_ontology
        rag_updated = True
    if req.rag_use_reranker is not None:
        rag_config["use_reranker"] = req.rag_use_reranker
        rag_updated = True
    if rag_updated:
        if isinstance(grounder, RagGrounder):
            await asyncio.to_thread(grounder.update_config, **rag_config)
        logger.info(f"RAG grounder config updated: {rag_config}")
    if req.transcriber_backend is not None:
        backend = req.transcriber_backend.strip().lower()
        if backend not in TRANSCRIBER_BACKENDS:
            backend = current_transcriber_backend
        if backend != current_transcriber_backend:
            current_transcriber_backend = backend
            transcriber_changed = True
            if req.transcriber_model is None:
                current_transcriber_model = await asyncio.to_thread(
                    _default_model_for, backend)
            logger.info(f"Transcriber backend set to: {current_transcriber_backend}")
    if (req.transcriber_model is not None
            and req.transcriber_model != current_transcriber_model):
        current_transcriber_model = req.transcriber_model
        transcriber_changed = True
        logger.info(f"Transcriber model set to: {current_transcriber_model}")
    # Transcriber and grounder are independent; rebuild each only if it changed.
    if grounder_changed:
        try:
            grounder = await asyncio.to_thread(create_grounder,
                                               current_grounder)
        except Exception as e:
            current_grounder = prev_grounder
            logger.error("Failed to load grounder: %s", e)
            raise HTTPException(
                status_code=400,
                detail=f"Could not load grounder: {e}") from e
        logger.info("Grounder reloaded: %s", current_grounder)
    if transcriber_changed:
        try:
            transcriber = await asyncio.to_thread(
                create_transcriber, current_transcriber_backend,
                current_transcriber_model, current_language
            )
        except Exception as e:
            current_transcriber_backend = prev_backend
            current_transcriber_model = prev_model
            current_language = prev_language
            logger.error("Failed to load transcriber: %s", e)
            raise HTTPException(
                status_code=400,
                detail=f"Could not load transcriber: {e}") from e
        logger.info(
            "Transcriber reloaded: backend=%s model=%s",
            current_transcriber_backend, current_transcriber_model
        )
    if req.llm_provider is not None:
        current_llm_provider = req.llm_provider
        logger.info(f"LLM provider set to: {current_llm_provider}")
    if req.llm_model is not None:
        current_llm_model = req.llm_model
        logger.info(f"LLM model set to: {current_llm_model}")
    if req.translation_mode is not None:
        mode = req.translation_mode.strip()
        if mode not in TRANSLATOR_BACKENDS:
            logger.warning("Ignoring unknown translation mode %r", mode)
            mode = translation_mode
        if mode != translation_mode:
            translation_mode = mode
            # Each backend has its own model list, so start from the new
            # backend's default, which a valid requested model replaces below
            current_translation_model = await asyncio.to_thread(
                _default_translation_model_for, text_translator_backend())
            logger.info(f"Translation mode set to: {translation_mode}")
    if (req.translation_model is not None
            and req.translation_model != current_translation_model):
        models = (await asyncio.to_thread(
            get_translator_models, text_translator_backend()))["models"]
        if req.translation_model in models:
            current_translation_model = req.translation_model
            logger.info(
                f"Translation model set to: {current_translation_model}")
        else:
            logger.warning("Ignoring unknown translation model %r",
                           req.translation_model)
    return {
        "language": current_language,
        "storage_enabled": storage_enabled(),
        "storage_audio": storage_keeps_audio(),
        "storage_notes": storage_keeps_notes(),
        "transcriber_backend": current_transcriber_backend,
        "transcriber_model": current_transcriber_model,
        "grounder": current_grounder,
        "rag_provider": rag_config["provider"],
        "rag_model": rag_config["model"],
        "rag_ontology": rag_config["ontology"],
        "rag_use_reranker": rag_config["use_reranker"],
        "llm_provider": current_llm_provider,
        "llm_model": current_llm_model,
        "translation_mode": translation_mode,
        "server_settings_locked": settings.app.get("lock_server_settings", False),
        "translation_model": current_translation_model,
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, case_id: str | None = None,
                             revision: int | None = None):
    """Capture and processing are decoupled into two tasks: one only drains the
    socket into an in-memory queue (so it is always drained and never
    overflows/disconnects), the other transcribes + grounds it at its own pace.

    Each connection records one segment of a case. With ``case_id`` it
    continues that stored case instead of starting a new one, unless the case
    was inferred from clinical notes or has moved on from ``revision``.
    Connections beyond
    ``app.max_recordings``, or while settings change, are refused.
    """
    await websocket.accept()
    logger.info("WebSocket connection established")

    inference_session = InferenceSessionCoordinator(websocket)
    max_recordings = settings.app.get("max_recordings", 0)
    full = max_recordings and \
        len(active_inference_sessions) >= max_recordings
    if settings_changing or audio_importing or full:
        refusal = "busy"
    else:
        active_inference_sessions.add(inference_session)
        try:
            if case_id is None:
                await inference_session.start_case()
                refusal = None
            else:
                refusal = await inference_session.continue_case(case_id,
                                                                revision)
        except Exception:
            active_inference_sessions.discard(inference_session)
            raise
    if refusal is not None:
        logger.warning("Refusing recording of case %s: %s", case_id,
                       RECORDING_REFUSALS[refusal])
        active_inference_sessions.discard(inference_session)
        await _ws_send_safe(
            websocket,
            {
                "type": "error",
                "error": RECORDING_REFUSALS[refusal],
                "reason": refusal,
                "fatal": True,
            },
        )
        try:
            await websocket.close(code=RECORDING_REFUSED_CLOSE_CODE)
        except (WebSocketDisconnect, RuntimeError):
            pass
        return
    await _ws_send_safe(websocket, inference_session.session_message())
    audio_queue: asyncio.Queue = asyncio.Queue()
    capture = asyncio.create_task(
        capture_audio(websocket, audio_queue, inference_session))
    consume = asyncio.create_task(
        consume_transcripts(websocket, audio_queue, inference_session)
    )

    try:
        # `capture` surfaces WebSocketDisconnect when the user ends the session.
        await asyncio.gather(capture, consume)
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    finally:
        consume.cancel()
        capture.cancel()
        await asyncio.gather(capture, consume, return_exceptions=True)
        await inference_session.invalidate("disconnect")
        await inference_session.wait_for_idle()
        active_inference_sessions.discard(inference_session)


async def capture_audio(
    websocket: WebSocket,
    queue: asyncio.Queue,
    inference_session: InferenceSessionCoordinator,
):
    """Capture: drain the socket into the queue. Never blocks transcription.

    Binary frames are audio. Text frames are JSON control messages. `pause` and
    `resume` take effect on arrival even when transcription lags behind the
    audio. A pause also queues a marker after the audio sent before it. `seed`,
    accepted once and only before any audio, carries the transcript recorded
    before this connection when it continues a session. `profile` carries the
    case metadata and the person using the app. `stop` ends the audio,
    so that what was said is transcribed and inferred on before the client
    closes.
    Surfaces WebSocketDisconnect to the gather; the sentinel lets the consumer's
    audio iterator (and thus the transcriber stream) end cleanly.
    """
    audio_received = False
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))
            if message.get("bytes") is not None:
                audio_received = True
                queue.put_nowait(message["bytes"])
            elif message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                    control = payload.get("type")
                except (ValueError, AttributeError):
                    payload, control = None, None
                if control == "profile":
                    inference_session.set_profile(payload.get("metadata"),
                                                  payload.get("user"))
                elif control == "seed":
                    seed = str(payload.get("text") or "").strip()
                    if audio_received or \
                            inference_session.seed is not None or not seed:
                        logger.warning(
                            "Ignoring a late, repeated or empty seed")
                        continue
                    inference_session.seed = seed
                    recorder = inference_session.recorder
                    # A new case keeps the earlier transcript too, so that it
                    # holds the whole interview
                    if recorder is not None and not recorder.reopened:
                        recorder.write_imported(seed)
                elif control == "pause" and not inference_session.paused:
                    inference_session.paused = True
                    if inference_session.recorder is not None:
                        inference_session.recorder.write_pause()
                    queue.put_nowait("pause")
                elif control == "resume" and inference_session.paused:
                    inference_session.paused = False
                    if inference_session.recorder is not None:
                        inference_session.recorder.write_resume()
                elif control == "stop":
                    queue.put_nowait(None)
                elif control not in ("pause", "resume"):
                    logger.warning("Ignoring control message %r",
                                   message["text"][:100])
    finally:
        queue.put_nowait(None)


async def consume_transcripts(websocket: WebSocket, queue: asyncio.Queue,
                              inference_session: InferenceSessionCoordinator):
    """Process: consume transcript events from the active transcriber and, for
    each committed event, translate, ground, save, and display it. Inference
    runs on the accumulated text once enough has arrived (see INFERENCE_MIN_WORDS).
    Once the audio ends, it infers on the rest and then sends ``stopped``.

    While paused no audio arrives and no new inference starts. Text committed
    from audio sent before the pause is still shown and stored, and held until
    resume. A transcript edit still infers again while paused, see
    ``InferenceSessionCoordinator.restart``.
    """
    streaming = isinstance(transcriber, StreamingTranscriber)

    async def audio_iter():
        while True:
            data = await queue.get()
            if data is None:
                return
            if data == "pause":
                if streaming:
                    yield bytes(PAUSE_SILENCE_BYTES)
                continue
            if inference_session.recorder is not None:
                inference_session.recorder.write_audio(data)
            yield data

    # Direct speech-to-English translation is a Whisper capability; for other
    # backends, non-English transcribes then translates the text. Captured at
    # connection start (settings changes apply on the next connection).
    direct_translate = (current_language != "en" and text_backend(
        translation_mode, current_transcriber_backend) is None)
    task = "translate" if direct_translate else "transcribe"

    last_infer = time.monotonic()

    # Chunk text waiting for its sentence to close before being translated.
    sentences = SentenceBuffer()
    last_chunk_at = time.monotonic()

    async def flush():
        nonlocal last_infer
        batch = inference_session.buffer.take()
        if batch is None:
            return
        text, anns, chunk_id, timestamp = batch
        last_infer = time.monotonic()
        await _start_inference(inference_session, chunk_id, timestamp, text, anns)

    # Translation is slow enough that doing it inline would stall consumption of
    # the transcript stream and the displayed text would fall behind the audio.
    # Sentences are queued and translated by a worker, which keeps them ordered.
    translations = asyncio.Queue()
    # Resets of the session when the buffered sentences began
    sentence_resets = inference_session.resets

    def queue_pending():
        batch = sentences.take()
        if batch is not None:
            translations.put_nowait((batch, sentence_resets))

    async def translation_worker():
        while True:
            batch, resets = await translations.get()
            try:
                done = await _flush_sentence(inference_session, batch,
                                             resets)
                if done is not None:
                    chunk_id, timestamp, text, anns = done
                    inference_session.committed.append((chunk_id, text, anns))
                    inference_session.buffer.add(text, anns, chunk_id,
                                                 timestamp)
                    if inference_session.buffer.ready and \
                            not inference_session.paused:
                        await flush()
            except Exception as e:
                logger.error(f"Translation failed: {e}", exc_info=True)
            finally:
                translations.task_done()

    async def idle_flush():
        # Flush text held over a pause once recording resumes, and pending
        # text that never reached the word threshold once it has waited long
        # enough, so a short trailing utterance still gets inferred.
        while True:
            await asyncio.sleep(1.0)
            if sentences.has_pending and \
                    time.monotonic() - last_chunk_at >= TRANSLATION_MAX_WAIT_S:
                queue_pending()
            if inference_session.paused:
                continue
            buf = inference_session.buffer
            if buf.ready or (buf.has_pending and time.monotonic() - last_infer
                             >= INFERENCE_MAX_WAIT_S):
                await flush()

    timer = asyncio.create_task(idle_flush())
    worker = asyncio.create_task(translation_worker())
    try:
        async for event in transcriber.stream(
                audio_iter(), language=current_language, task=task):
            if not event.committed:
                await _ws_send_safe(websocket,
                                    {"type": "preview", "text": event.text})
                continue
            if inference_session.resets != sentence_resets:
                sentences.take()
                sentence_resets = inference_session.resets
            # One bad event shouldn't kill the session.
            try:
                committed = await _handle_committed(
                    inference_session, event, direct_translate, sentences)
                if event.text.strip():
                    last_chunk_at = time.monotonic()
                if sentences.ready:
                    queue_pending()
            except Exception as e:
                logger.error(f"Error on event {event.id}: {e}", exc_info=True)
                continue
            if committed is None:
                continue
            chunk_id, timestamp, text, anns = committed
            inference_session.committed.append((chunk_id, text, anns))
            inference_session.buffer.add(text, anns, chunk_id, timestamp)
            if inference_session.buffer.ready and \
                    not inference_session.paused:
                await flush()
        # Translate and infer on whatever is left when the stream ends
        queue_pending()
        await translations.join()
        await flush()
        await inference_session.wait_for_idle()
        await _ws_send_safe(websocket, {"type": "stopped"})
    finally:
        timer.cancel()
        worker.cancel()


async def _handle_committed(inference_session: InferenceSessionCoordinator,
                            event, direct_translate: bool, sentences=None):
    """Ground, save, and display one committed transcript event.

    Text that still needs translating is shown immediately and buffered into
    `sentences`; its English arrives later via _flush_sentence. Returns
    (chunk_id, timestamp, english_text, annotations) for the caller to
    accumulate toward inference, or None if nothing is ready yet.
    """
    chunk_id = event.id
    resets = inference_session.resets
    timestamp = event.timestamp
    original_transcript = None
    english_text = event.text
    total_start = time.perf_counter()
    grounding_s = 0.0
    save_s = 0.0
    emit_s = 0.0

    # Translation needs whole sentences, but the spoken text can be shown as
    # soon as it is transcribed, so the two are decoupled.
    needs_translation = (not direct_translate and current_language != "en"
                         and event.text.strip())
    if needs_translation:
        await _ws_send_safe(inference_session.websocket, {
            "type": "transcript",
            "chunk_id": chunk_id,
            "timestamp": timestamp,
            "transcript": "",
            "annotations": [],
            "original_transcript": event.text,
            "original_language": current_language,
            "pending_translation": True,
        })
        sentences.add(event.text, chunk_id, timestamp)
        return None

    # Ground the (final, English) text without blocking the loop
    annotations = []
    if english_text:
        grounding_start = time.perf_counter()
        annotations = await asyncio.to_thread(grounder.annotate, english_text)
        grounding_s = time.perf_counter() - grounding_start

    if not english_text:
        return None
    if inference_session.resets != resets:
        return None

    recorder = inference_session.recorder
    if recorder is not None:
        save_start = time.perf_counter()
        recorder.write_chunk(
            chunk_id, timestamp, english_text, annotations,
            timings={"ground_s": round(grounding_s, 3)},
            original_text=original_transcript,
            original_language=(current_language
                               if original_transcript else None),
        )
        save_s = time.perf_counter() - save_start

    # Send transcript to client
    msg = {
        "type": "transcript",
        "chunk_id": chunk_id,
        "timestamp": timestamp,
        "transcript": english_text,
        "annotations": display_annotations(annotations),
    }
    if original_transcript:
        msg["original_transcript"] = original_transcript
        msg["original_language"] = current_language
    emit_start = time.perf_counter()
    await _ws_send_safe(inference_session.websocket, msg)
    emit_s = time.perf_counter() - emit_start
    total_s = time.perf_counter() - total_start
    logger.info(
        "Chunk %s processed in %.2fs (ground=%.2fs save=%.2fs emit=%.2fs "
        "text_chars=%d annotations=%d)",
        chunk_id, total_s, grounding_s, save_s, emit_s,
        len(english_text), len(annotations)
    )
    logger.debug(f"Chunk {chunk_id}: {english_text}")

    return chunk_id, timestamp, english_text, annotations


async def _start_inference(inference_session: InferenceSessionCoordinator,
                           chunk_id: str, timestamp: float,
                           text: str, annotations: list):
    """Queue a chunk for coalesced inference dispatch."""
    await inference_session.enqueue(chunk_id, timestamp, text, annotations)


# Max total clinical notes size in characters
MAX_NOTE_SIZE = 100_000


# Share of an audio import's progress taken by transcription, the rest is
# translation
TRANSCRIBE_SHARE = 0.9


def import_translator():
    """Return the translator for an imported recording.

    An imported recording is always transcribed, to keep its original text,
    so when the transcriber translates speech itself MADLAD translates the
    text instead.
    """
    if text_backend(translation_mode, current_transcriber_backend):
        return current_translator()
    return create_translator("madlad")


async def translate_transcript(text, language, progress):
    """Translate a transcript to English in sentence batches, as live
    transcripts are, calling ``progress`` with the fraction done."""
    buffer = SentenceBuffer()
    batches = []
    # Words are added one at a time, so batches end at sentence ends
    for word in text.split():
        buffer.add(word, None, None)
        if buffer.ready:
            batches.append(buffer.take()[0])
    if buffer.has_pending:
        batches.append(buffer.take()[0])
    translator = import_translator()
    english = []
    for i, batch in enumerate(batches, 1):
        english.append(await translator.translate(
            batch, language, language_name=get_language_name(language)))
        progress(i / len(batches))
    # Translators return the text they were given when they fail
    if english == batches:
        raise RuntimeError("The transcript came back untranslated")
    return " ".join(t.strip() for t in english if t and t.strip())


def _ndjson(item: dict) -> bytes:
    return (json.dumps(item) + "\n").encode()


def _import_busy() -> bool:
    return bool(active_inference_sessions) or settings_changing \
        or audio_importing


def _end_audio_import(_=None):
    global audio_importing
    audio_importing = False


def recording_model(language):
    """Return the transcriber backend and model for an imported recording."""
    if language != current_language and settings.dialogue.language_transcribers:
        return language_transcriber_with_model(language)
    return current_transcriber_backend, current_transcriber_model


def recording_transcriber(language):
    """Return the transcriber for an imported recording in a language.

    This is the live transcriber, unless the language needs another one,
    which is then loaded for this recording only.
    """
    backend, model = recording_model(language)
    same = (backend, model) == (current_transcriber_backend,
                                current_transcriber_model)
    if language == current_language or (
            same and not transcriber.LANGUAGE_AT_BUILD):
        return transcriber
    return create_transcriber(backend, model, language)


async def _import_audio(data: bytes, name: str, language: str):
    """Transcribe an audio file, and translate it if it isn't in English,
    yielding NDJSON lines: {"progress": percent} while it runs, then
    the result, or {"error": code}. If translation fails the result keeps the
    untranslated transcript and sets ``translation_failed``."""
    global audio_importing
    if _import_busy():
        yield _ndjson({"error": "busy"})
        return
    audio_importing = True
    backend, model = recording_model(language)
    loop = asyncio.get_running_loop()
    updates: asyncio.Queue = asyncio.Queue()

    def progress(fraction):
        loop.call_soon_threadsafe(updates.put_nowait, fraction)

    def transcribe():
        return transcribe_audio(data, recording_transcriber(language),
                                language, progress)

    task = asyncio.ensure_future(asyncio.to_thread(transcribe))
    task.add_done_callback(lambda _: updates.put_nowait(None))
    try:
        shown = 0
        while (fraction := await updates.get()) is not None:
            percent = int(fraction * TRANSCRIBE_SHARE * 100)
            if percent > shown:
                shown = percent
                yield _ndjson({"progress": percent})
        try:
            segments = task.result()
        except UnreadableAudio:
            yield _ndjson({"error": "unreadable"})
            return
        except NotImplementedError:
            yield _ndjson({"error": "unsupported"})
            return
        except Exception:
            logger.exception("Transcribing %s failed", name)
            yield _ndjson({"error": "failed"})
            return
        if not segments:
            yield _ndjson({"error": "no_speech"})
            return
        text = " ".join(segments)
        result = {"text": text, "original_text": None,
                  "transcribed": True, "language": language,
                  "transcriber_backend": backend,
                  "transcriber_model": model}
        if language != "en":
            share = 1 - TRANSCRIBE_SHARE
            done = asyncio.Queue()
            job = asyncio.ensure_future(translate_transcript(
                text, language, done.put_nowait))
            job.add_done_callback(lambda _: done.put_nowait(None))
            while (fraction := await done.get()) is not None:
                percent = int((TRANSCRIBE_SHARE + fraction * share) * 100)
                if percent > shown:
                    shown = percent
                    yield _ndjson({"progress": percent})
            result["original_text"] = text
            try:
                result["text"] = job.result()
            except Exception:
                # The transcript is kept, untranslated, for the user to see
                logger.exception("Translating %s failed", name)
                result["translation_failed"] = True
        yield _ndjson(result)
    finally:
        # The model stays busy until the transcription thread ends, even if
        # the client went away
        if task.done():
            _end_audio_import()
        else:
            task.add_done_callback(_end_audio_import)


class TranslateRequest(BaseModel):
    text: str
    language: str


@app.post("/translate-text")
async def translate_corrected_text(req: TranslateRequest):
    """Translate the corrected transcript of an imported recording to
    English, in sentence batches as on import."""
    if req.language == "en":
        return {"text": req.text}
    try:
        text = await translate_transcript(req.text, req.language,
                                          lambda fraction: None)
    except Exception:
        logger.exception("Translating corrected text failed")
        raise HTTPException(status_code=503, detail="Translation failed")
    return {"text": text}


@app.post("/document-text")
async def read_document_text(request: Request, name: str,
                             language: str | None = None):
    """Return the text of a PDF or document image sent as the raw request
    body, given its file name, and whether it was read with OCR.

    An audio file is transcribed instead, in ``language`` or else the live
    language, with an NDJSON reply, see _import_audio.
    """
    if is_audio(name):
        if _import_busy():
            raise HTTPException(status_code=409, detail="busy")
        return StreamingResponse(
            _import_audio(await request.body(), name,
                          language or current_language),
            media_type="application/x-ndjson")
    try:
        text, ocr = await asyncio.to_thread(document_text,
                                            await request.body(), name)
    except ValueError:
        raise HTTPException(status_code=400, detail="Unsupported file type")
    except OcrUnavailable as e:
        logger.error("OCR failed for %s: %s", name, e)
        raise HTTPException(status_code=503, detail="OCR is unavailable")
    except Exception:
        raise HTTPException(status_code=400, detail="Unreadable document")
    if not text.strip():
        raise HTTPException(status_code=422, detail="No text found")
    return {"text": text, "ocr": ocr}


async def _store_note_inference(
    req: ClinicalNotesRequest, request: dict, result: dict
) -> CaseRecorder | None:
    """Store an inference made from clinical notes in the stored case it was
    made on, else in a new case, and return the recorder that stored it."""
    if not storage_enabled():
        return None
    case_id = req.case_id
    run_info = await _run_info()
    # No await from here on, so no connection can take the case meanwhile
    if case_id is not None and case_changed(case_id, req.revision):
        raise HTTPException(status_code=409, detail="changed")
    if case_id is not None and (
        case_id in _recording_case_ids() or find_case(case_id) is None
    ):
        logger.warning("Cannot add to case %s, starting a new one", case_id)
        case_id = None
    recorder = CaseRecorder(
        request["session_id"], 0, run_info, case_id=case_id, kind="notes"
    )
    recorder.write_inference(request, result, shown_at=time.time())
    recorder.close(request["metadata"], parse_user(req.user))
    logger.info("Stored clinical-notes inference in case %s", recorder.case_id)
    return recorder


@app.post("/clinical-notes")
async def set_clinical_notes(req: ClinicalNotesRequest):
    """Infer once from clinical notes, store the result in ``case_id`` or a
    new case, and return it.

    A case is inferred either from a voice recording or from clinical notes,
    so notes cannot join a case that is or was recorded.
    """
    notes = [n.model_dump(exclude_defaults=True) | {"text": n.text.strip()}
             for n in req.notes]
    if sum(len(n["text"]) for n in notes) > MAX_NOTE_SIZE:
        raise HTTPException(status_code=413,
                            detail="Clinical notes too large (max 100KB)")
    if req.case_id is not None and (
        req.case_id in _recording_case_ids()
        or "recording" in await asyncio.to_thread(case_sources, req.case_id)
    ):
        raise HTTPException(
            status_code=409, detail="Clinical notes cannot join a recorded case"
        )
    if storage_enabled() and req.case_id is not None and \
            case_changed(req.case_id, req.revision):
        raise HTTPException(status_code=409, detail="changed")

    note_text = "\n\n".join(n["text"] for n in notes)
    annotations = await asyncio.to_thread(grounder.annotate, note_text)
    session_id = str(uuid.uuid4())
    request = {
        "chunk_id": "note-" + str(uuid.uuid4()),
        "timestamp": time.time(),
        "clinical_notes": notes,
        "text": "",
        "annotations": [a.to_json() for a in annotations],
        "metadata": Metadata.from_dict(req.metadata).to_dict(),
        "session_id": session_id,
        "session_generation": 0,
    }
    try:
        # Inference reads only the English text of each note
        response = await inference_client.post("/clinical_note", json={
            **request, "clinical_notes": [
                {"filename": n["filename"], "text": n["text"]}
                for n in notes]})
        response.raise_for_status()
        result = {**response.json(), "source": "clinical_note"}
    finally:
        await _reset_inference_session(session_id, 0)
    recorder = await _store_note_inference(req, request, result)
    return {**result,
            "case_id": recorder.case_id if recorder else None,
            "revision": recorder.revision if recorder else None}


class ReinferRequest(BaseModel):
    # The whole transcript as shown
    transcript: str
    case_id: str | None = None
    # The revision of that case on screen
    revision: int | None = None
    metadata: dict | None = None
    user: dict | None = None


class TranscriptEditRequest(ReinferRequest):
    # The whole transcript inference reads, as shown before the edit
    before: str
    # The last chunk shown when the edit began, the last one it covers
    shown_through: str | None = None
    # The recording session, if recording
    session_id: str | None = None


async def _infer_once(req, text, annotations, edit_id=None):
    """Infer once from ``text`` and store the inference in its case.

    With ``edit_id`` the inference follows that transcript edit of
    ``req``, which is stored with it. A case still being recorded after a
    short wait is refused, and nothing is stored for a case that is not
    stored. Returns the inference and the revision that stored it, if any.
    """
    if storage_enabled() and req.case_id is not None and \
            case_changed(req.case_id, req.revision):
        raise HTTPException(status_code=409, detail="changed")
    session_id = str(uuid.uuid4())
    user = parse_user(req.user)
    request = {
        "chunk_id": edit_id or uuid.uuid4().hex,
        "timestamp": time.time(),
        "text": text,
        "annotations": [a.to_json() for a in annotations],
        "metadata": Metadata.from_dict(req.metadata).to_dict(),
        "session_id": session_id,
        "session_generation": 0,
    }
    try:
        response = await inference_client.post("/infer", json=request)
        response.raise_for_status()
        result = response.json()
    finally:
        await _reset_inference_session(session_id, 0)
    if storage_enabled() and req.case_id is not None:
        run_info = await _run_info()
        await _wait_for_case_release(req.case_id)
        # No await from here on, so no connection can take the case meanwhile
        if case_changed(req.case_id, req.revision):
            raise HTTPException(status_code=409, detail="changed")
        if req.case_id in _recording_case_ids():
            raise HTTPException(status_code=409, detail="in_use")
        if find_case(req.case_id) is None:
            logger.warning("Not storing the inference in unknown case %s",
                           req.case_id)
            return result, None
        recorder = CaseRecorder(session_id, 0, run_info, case_id=req.case_id,
                                kind="edit" if edit_id else "inference")
        if edit_id:
            recorder.write_edit(edit_id, req.shown_through, req.before, text,
                                annotations, live=False, user=user)
        recorder.write_inference(request, result, shown_at=time.time(),
                                 edit_id=edit_id)
        recorder.close(request["metadata"], user)
        return result, recorder.revision
    return result, None


@app.post("/reinfer")
async def reinfer(req: ReinferRequest):
    """Infer once more from the transcript on screen and store it in its
    case, as after a change to the case profile."""
    text = " ".join(req.transcript.split())
    if not text:
        raise HTTPException(status_code=400, detail="Empty transcript")
    annotations = await asyncio.to_thread(grounder.annotate, text)
    result, revision = await _infer_once(req, text, annotations)
    return {"inference": result, "revision": revision}


@app.post("/transcript-edit")
async def edit_transcript(req: TranscriptEditRequest):
    """Replace the transcript shown so far with an edited one and infer again.

    While recording, the session restarts from the edited transcript, followed
    by anything committed after ``shown_through``, and its inference arrives
    over the WebSocket. Otherwise the inference is made here and returned.
    """
    after = " ".join(req.transcript.split())
    if not after:
        raise HTTPException(status_code=400, detail="Empty transcript")
    edit_id = uuid.uuid4().hex
    annotations = await asyncio.to_thread(grounder.annotate, after)
    session = next((s for s in active_inference_sessions
                    if s.session_id == req.session_id), None)
    logger.info("Edit %s through chunk %s %s", edit_id, req.shown_through,
                "while recording" if session else "after recording")
    result, revision = None, None
    if session is not None:
        # The session has moved on to a new case since the edit began
        if session.recorder is not None and \
                session.recorder.case_id != req.case_id:
            raise HTTPException(status_code=409, detail="changed")
        if session.recorder is not None:
            session.recorder.write_edit(edit_id, req.shown_through,
                                        req.before, after, annotations,
                                        live=True, user=parse_user(req.user))
        await session.restart(after, annotations, req.shown_through,
                              edit_id)
    else:
        result, revision = await _infer_once(req, after, annotations,
                                             edit_id)
    return {
        "edit_id": edit_id,
        "transcript": after,
        "annotations": display_annotations(annotations),
        "inference": result,
        "revision": revision,
    }


@app.post("/reset")
async def reset_session(req: ResetRequest):
    """Start a new case on one session and reset its inference."""
    sessions = [session for session in active_inference_sessions
                if session.session_id == req.session_id]
    await asyncio.gather(
        *(session.invalidate("reset") for session in sessions),
        return_exceptions=True,
    )
    if not sessions:
        await _reset_inference_session(req.session_id,
                                       req.session_generation)
    return {"status": "reset"}


def _client_host(request):
    return request.client.host if request.client else None


def _require_cases_browsable(request) -> None:
    if not cases_browsable(_client_host(request)):
        raise HTTPException(status_code=404, detail="Case browsing is disabled")


def _recording_case_ids() -> set[str]:
    return {
        session.recorder.case_id
        for session in active_inference_sessions
        if session.recorder is not None
    }


async def _wait_for_case_release(case_id):
    """Wait a while for a connection that just stopped to close the case."""
    deadline = time.monotonic() + CASE_RELEASE_WAIT_S
    while case_id in _recording_case_ids() and time.monotonic() < deadline:
        await asyncio.sleep(0.1)


@app.get("/cases")
async def get_cases(request: Request) -> list[dict]:
    """List stored cases, newest first, for the History view."""
    _require_cases_browsable(request)
    cases = await asyncio.to_thread(list_cases)
    recording = _recording_case_ids()
    return [{**case, "in_progress": case["case_id"] in recording}
            for case in cases]


@app.get("/cases/{case_id}")
async def get_case(case_id: str, request: Request) -> dict:
    """Return everything stored for one case."""
    _require_cases_browsable(request)
    case = await asyncio.to_thread(load_case, case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Unknown case")
    return {**case, "in_progress": case_id in _recording_case_ids()}


class NewCaseRequest(BaseModel):
    metadata: dict | None = None
    user: dict | None = None


@app.post("/cases")
async def new_case(req: NewCaseRequest):
    """Store a new case with nothing recorded and return its ID and
    revision. The case ID is required, and one that a stored case already
    has is refused."""
    if not storage_enabled():
        raise HTTPException(status_code=404, detail="Storage is off")
    metadata = Metadata.from_dict(req.metadata).to_dict()
    if not metadata["case_id"]:
        raise HTTPException(status_code=422, detail="case_id is required")
    if _case_id_taken(metadata["case_id"]):
        raise HTTPException(status_code=409, detail="taken")
    case_id = create_case(metadata, parse_user(req.user))
    return {"case_id": case_id, "revision": case_revision(case_id)}


class CaseMetadataRequest(BaseModel):
    # The revision of the case on screen
    revision: int | None = None
    metadata: dict | None = None
    user: dict | None = None


@app.post("/cases/{case_id}/metadata")
async def set_case_metadata(case_id: str, req: CaseMetadataRequest) -> dict:
    """Save the metadata of a stored case that is not being recorded."""
    if not storage_enabled() or find_case(case_id) is None:
        raise HTTPException(status_code=404, detail="Unknown case")
    if case_id in _recording_case_ids():
        raise HTTPException(status_code=409, detail="in_use")
    if case_changed(case_id, req.revision):
        raise HTTPException(status_code=409, detail="changed")
    metadata = Metadata.from_dict(req.metadata).to_dict()
    return {"revision": save_metadata(case_id, metadata, parse_user(req.user))}


@app.get("/cases/{case_id}/audio")
async def get_case_audio(case_id: str, request: Request,
                         part: int = 0) -> FileResponse:
    """Serve the audio recorded in one part of a case, if it was stored."""
    _require_cases_browsable(request)
    path = case_audio_path(case_id, part)
    if path is None:
        raise HTTPException(status_code=404, detail="No audio for this case")
    return FileResponse(path, media_type="audio/wav")


@app.get("/")
async def get_index():
    """Serve the index page."""
    with open(os.path.join(templates_dir, "index.html"), "r") as fh:
        html_content = fh.read()
    notice_html = load_onboarding_notice_html(
        settings.app.onboarding_notice.file,
    )
    html_content = render_onboarding_notice(
        html_content,
        notice_html=notice_html,
        notice_version=settings.app.onboarding_notice.version,
    )
    html_content = html_content.replace(
        "__CODA_UI_LANGUAGE__", json.dumps(settings.app.ui_language),
    ).replace(
        "__CODA_WORDING__", json.dumps(settings.app.wording),
    ).replace("__CODA_VERSION__", html.escape(
        " · ".join(filter(None, [get_version_label(), settings.site,
                            settings.usecase]))))
    if not settings.app.get("show_case_profile", True):
        html_content = html_content.replace(
            "<body",
            '<body data-show-case-profile="false"',
            1,
        )
    if not settings.app.get("show_user_profile", True):
        html_content = html_content.replace(
            "<body",
            '<body data-show-user-profile="false"',
            1,
        )
    if not settings.app.get("show_cod_result", True):
        html_content = html_content.replace(
            "<body",
            '<body data-show-cod-result="false"',
            1,
        )
    if not settings.app.get("show_clinical_note", False):
        html_content = html_content.replace(
            "<body",
            '<body data-show-clinical-note="false"',
            1,
        )
    if settings.app.get("show_clinical_note", False) and \
            settings.app.get("documents_first", False):
        html_content = html_content.replace(
            "<body",
            '<body data-documents-first="true"',
            1,
        )
    if not settings.app.get("show_mccd", False):
        html_content = html_content.replace(
            "<body",
            '<body data-show-mccd="false"',
            1,
        )
    return HTMLResponse(content=html_content)


@app.api_route("/health", methods=["GET", "HEAD"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": __version__,
            "commit": get_commit()}


# Pages of the case-based interface, under /app
app.include_router(pages_router)

# Served after API routes so /static never shadows application endpoints.
app.mount("/static", StaticFiles(directory=static_dir), name="static")
