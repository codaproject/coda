"""Tests for per-case storage (coda.app.storage) and its server wiring."""

import asyncio
import io
import json
import logging
import time
import wave
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, WebSocketDisconnect
from fastapi.testclient import TestClient

from coda.app import server
from coda.app.storage import CaseRecorder, case_audio_path, list_cases, load_case
from coda.config import configure_logging, reload_settings

STORAGE_ENV_VARS = (
    "CODA_STORAGE__ENABLED",
    "CODA_STORAGE__BROWSE",
    "CODA_STORAGE__OUTPUT_DIR",
    "CODA_STORAGE__STORE__AUDIO",
    "CODA_STORAGE__STORE__INFERENCE",
    "CODA_STORAGE__STORE__NOTES",
    "CODA_LOGGING__FILE",
)


class DummyWebSocket:
    def __init__(self):
        self.messages = []

    async def send_json(self, data):
        self.messages.append(data)


class FakeAnnotation:
    def __init__(self, text: str):
        self.text = text

    def to_json(self) -> dict:
        return {"text": self.text}


class GroundedAnnotation:
    """Serializes like a gilda Annotation with one match."""

    def to_json(self) -> dict:
        return {"text": "fever", "start": 0, "end": 5, "matches": [
            {"term": {"db": "MESH", "id": "D005334", "entry_name": "Fever"}}]}


class FakeResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self) -> dict:
        return dict(self.payload)


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch):
    for var in STORAGE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    reload_settings()
    yield
    monkeypatch.undo()
    reload_settings()


@pytest.fixture
def storage_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("CODA_STORAGE__ENABLED", "true")
    monkeypatch.setenv("CODA_STORAGE__OUTPUT_DIR", str(tmp_path))
    reload_settings()
    return tmp_path


@pytest.fixture
def offline_server(monkeypatch):
    async def fake_run_info() -> dict:
        return {"language": "en"}

    async def fake_reset(session_id, generation):
        return None

    monkeypatch.setattr(server, "_run_info", fake_run_info)
    monkeypatch.setattr(server, "_reset_inference_session", fake_reset)
    monkeypatch.setattr(server, "grounder", SimpleNamespace(annotate=lambda text: []))
    monkeypatch.setattr(server, "current_language", "en")


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def case_dirs(root) -> list:
    return sorted(p for p in root.iterdir() if p.is_dir())


def test_recorder_writes_case_files(storage_dir):
    recorder = CaseRecorder("session-abcdef12", 0, {"language": "sw"})
    recorder.write_chunk("c1", 1.5, "fever for three days",
                         [FakeAnnotation("fever")], {"translate_s": 0.1},
                         original_text="homa kwa siku tatu",
                         original_language="sw")
    recorder.write_inference(
        {"chunk_id": "c1", "timestamp": 1.5, "metadata": {"age": 3}},
        {"causes": {"X": {"score": 0.9}}, "questions": ["How old?"],
         "timings": {"request_s": 1.0}},
        shown_at=100.0,
    )
    recorder.close({"age": 3}, {"name": "Amina", "id": "CHW-7"})

    case_dir = recorder.case_dir
    assert case_dir.parent == storage_dir
    assert case_dir.name.endswith("_session-_g0")
    assert (case_dir / "transcript_en.txt").read_text() == "fever for three days\n"
    assert (case_dir / "transcript_sw.txt").read_text() == "homa kwa siku tatu\n"

    [chunk] = read_jsonl(case_dir / "chunks.jsonl")
    assert chunk["annotations"] == [{"text": "fever"}]
    assert chunk["original_language"] == "sw"

    [inference] = read_jsonl(case_dir / "inference.jsonl")
    assert inference["questions"] == ["How old?"]
    assert inference["shown_at"] == 100.0
    assert inference["metadata"] == {"age": 3}

    assert [t["kind"] for t in read_jsonl(case_dir / "timing.jsonl")] == \
        ["chunk", "inference"]

    manifest = json.loads((case_dir / "manifest.json").read_text())
    assert manifest["run_info"] == {"language": "sw"}
    assert manifest["ended_at"] is not None
    assert manifest["metadata"] == {"age": 3}
    assert manifest["user"] == {"name": "Amina", "id": "CHW-7"}
    assert not (case_dir / "audio.wav").exists()


def test_store_flags_disable_files(storage_dir, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__STORE__INFERENCE", "false")
    reload_settings()
    recorder = CaseRecorder("session-a", 0, {})
    recorder.write_inference({}, {"questions": ["q"]}, shown_at=1.0)
    recorder.close()
    assert not (recorder.case_dir / "inference.jsonl").exists()


@pytest.mark.asyncio
async def test_next_case_id_follows_saved_cases(storage_dir, monkeypatch):
    monkeypatch.setattr(server, "last_issued_case_number", 0)
    assert await server.next_case_id() == {"case_id": "CODA-001"}
    for session_id, case_id in [("a", "CODA-007"), ("b", "custom")]:
        CaseRecorder(session_id, 0, {}).close({"case_id": case_id})
    assert await server.next_case_id() == {"case_id": "CODA-008"}


async def test_next_case_ids_are_not_handed_out_twice(storage_dir,
                                                      monkeypatch):
    monkeypatch.setattr(server, "last_issued_case_number", 0)
    issued = await asyncio.gather(*(server.next_case_id() for _ in range(3)))
    assert [i["case_id"] for i in issued] == \
        ["CODA-001", "CODA-002", "CODA-003"]


def test_pauses_recorded_in_manifest(storage_dir):
    recorder = CaseRecorder("session-a", 0, {})
    recorder.write_pause()
    recorder.write_resume()
    recorder.write_pause()
    recorder.close()

    manifest = json.loads((recorder.case_dir / "manifest.json").read_text())
    first, second = manifest["pauses"]
    assert first["paused_at"] <= first["resumed_at"]
    assert second["resumed_at"] is None


def test_audio_is_written_as_wav(storage_dir, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__STORE__AUDIO", "true")
    reload_settings()
    recorder = CaseRecorder("session-a", 0, {})
    recorder.write_audio(b"\x00\x01" * 1600)
    recorder.close()
    with wave.open(str(recorder.case_dir / "audio.wav")) as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getnframes() == 1600


@pytest.mark.asyncio
async def test_nothing_written_when_storage_disabled(offline_server, tmp_path,
                                                     monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__OUTPUT_DIR", str(tmp_path))
    reload_settings()
    session = server.InferenceSessionCoordinator(DummyWebSocket(), "session-a")
    await session.start_case()
    event = SimpleNamespace(id="c1", timestamp=0.0, text="fever")
    await server._handle_committed(session, event, direct_translate=False)
    await session.invalidate("reset")
    await session.invalidate("disconnect")

    assert session.recorder is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_reset_starts_new_case(offline_server, storage_dir):
    session = server.InferenceSessionCoordinator(DummyWebSocket(), "session-a")
    await session.start_case()
    event = SimpleNamespace(id="c1", timestamp=0.0, text="fever")
    await server._handle_committed(session, event, direct_translate=False)
    await session.invalidate("reset")
    await session.invalidate("disconnect")

    assert session.recorder is None
    first, second = case_dirs(storage_dir)
    assert first.name.endswith("_g0") and second.name.endswith("_g1")
    assert len(read_jsonl(first / "chunks.jsonl")) == 1
    assert (second / "chunks.jsonl").read_text() == ""
    for case_dir in (first, second):
        manifest = json.loads((case_dir / "manifest.json").read_text())
        assert manifest["ended_at"] is not None


@pytest.mark.asyncio
async def test_targeted_reset_only_rotates_target_case(offline_server,
                                                       storage_dir):
    session_a = server.InferenceSessionCoordinator(DummyWebSocket(), "session-a")
    session_b = server.InferenceSessionCoordinator(DummyWebSocket(), "session-b")
    await session_a.start_case()
    await session_b.start_case()
    recorder_b = session_b.recorder
    original_sessions = set(server.active_inference_sessions)
    server.active_inference_sessions.clear()
    server.active_inference_sessions.update({session_a, session_b})
    try:
        await server.reset_session(server.ResetRequest(session_id="session-a"))
    finally:
        server.active_inference_sessions.clear()
        server.active_inference_sessions.update(original_sessions)

    assert session_a.recorder.case_id.endswith("_g1")
    assert session_b.recorder is recorder_b
    session_a.end_case()
    session_b.end_case()


def test_reset_needs_a_session():
    assert TestClient(server.app).post("/reset").status_code == 422


async def test_reset_of_a_closed_session_resets_only_its_inference(
        offline_server, monkeypatch):
    live = server.InferenceSessionCoordinator(DummyWebSocket(), "session-b")
    monkeypatch.setattr(server, "active_inference_sessions", {live})
    resets = []

    async def fake_reset(session_id, generation):
        resets.append((session_id, generation))

    monkeypatch.setattr(server, "_reset_inference_session", fake_reset)
    await server.reset_session(server.ResetRequest(session_id="session-a"))

    assert resets == [("session-a", None)]
    assert live.generation == 0


@pytest.mark.asyncio
async def test_inference_results_recorded_unless_stale(offline_server,
                                                       storage_dir, monkeypatch):
    session = server.InferenceSessionCoordinator(DummyWebSocket(), "session-a")
    await session.start_case()

    async def fake_post(path, json):
        return FakeResponse({"chunk_id": json["chunk_id"], "questions": ["q1"]})

    monkeypatch.setattr(server, "inference_client",
                        SimpleNamespace(post=fake_post))
    batch = server.CoalescedInferenceBatch(
        chunk_id="c1", timestamp=0.0, text="fever", annotations=[],
        queued_at=0.0, chunk_count=1)
    await server.process_inference(session, 0, batch, buffer_wait_s=0.0)
    await server.process_inference(session, 7, batch, buffer_wait_s=0.0)
    case_dir = session.recorder.case_dir
    session.end_case()

    [record] = read_jsonl(case_dir / "inference.jsonl")
    assert record["questions"] == ["q1"]
    assert record["shown_at"] is not None


async def test_connections_keep_their_own_profile_and_user(
        offline_server, storage_dir, monkeypatch):
    posted = []

    async def fake_post(path, json):
        posted.append((json["session_id"], json["metadata"]))
        return FakeResponse({"chunk_id": json["chunk_id"]})

    monkeypatch.setattr(server, "inference_client",
                        SimpleNamespace(post=fake_post))
    sessions = {}
    for name, age in [("Ana", 3), ("Ben", 40)]:
        session = server.InferenceSessionCoordinator(DummyWebSocket(), name)
        await session.start_case()
        profile = {"type": "profile", "user": {"name": name, "id": name},
                   "metadata": {"case_id": f"CODA-{age}",
                                "profile": {"age": {"value": age,
                                                    "unit": "years"}}}}
        with pytest.raises(WebSocketDisconnect):
            await server.capture_audio(ScriptedWebSocket([
                {"type": "websocket.receive", "text": json.dumps(profile)},
                {"type": "websocket.disconnect", "code": 1000}]),
                asyncio.Queue(), session)
        sessions[name] = session
    batch = server.CoalescedInferenceBatch(
        chunk_id="c1", timestamp=0.0, text="fever", annotations=[],
        queued_at=0.0, chunk_count=1)
    for session in sessions.values():
        await server.process_inference(session, 0, batch, buffer_wait_s=0.0)

    assert [(s, m["case_id"]) for s, m in posted] == \
        [("Ana", "CODA-3"), ("Ben", "CODA-40")]
    for name, session in sessions.items():
        case_dir = session.recorder.case_dir
        session.end_case()
        manifest = json.loads((case_dir / "manifest.json").read_text())
        assert manifest["user"] == {"name": name, "id": name}
        assert manifest["metadata"]["case_id"] == \
            {"Ana": "CODA-3", "Ben": "CODA-40"}[name]


def test_configure_logging_writes_to_file(monkeypatch, tmp_path):
    log_file = tmp_path / "logs" / "coda.log"
    monkeypatch.setenv("CODA_LOGGING__FILE", str(log_file))
    reload_settings()
    root = logging.getLogger()
    previous_handlers, previous_level = root.handlers[:], root.level
    try:
        configure_logging()
        logging.getLogger("coda.test").info("hello storage")
        for handler in root.handlers:
            handler.flush()
    finally:
        for handler in root.handlers:
            if handler not in previous_handlers:
                handler.close()
        root.handlers[:] = previous_handlers
        root.setLevel(previous_level)
    assert "hello storage" in log_file.read_text()


MALARIA = {"name": "Malaria", "identifiers": {"icd10": "B54"}, "score": 0.7}
SEPSIS = {"name": "Sepsis", "identifiers": {"icd10": "A41.9"}, "score": 0.2}
PROFILE = {"profile": {"age": {"value": 3, "unit": "years"},
                       "stillbirth": False}}
NEW_CASE = {"case_id": "CODA-001", **PROFILE}
NEW_CASE_REQUEST = {"metadata": NEW_CASE}


def record_case(session_id: str, close: bool = True) -> CaseRecorder:
    recorder = CaseRecorder(session_id, 0, {"language": "sw"})
    recorder.write_chunk("c1", 1.5, "fever for three days",
                         [GroundedAnnotation()], {},
                         original_text="homa kwa siku tatu",
                         original_language="sw")
    recorder.write_inference(
        {"chunk_id": "c1", "metadata": PROFILE},
        {"causes": {"icd10:B54": MALARIA, "icd10:A41.9": SEPSIS},
         "reasoning": "Fever in a malaria area.", "questions": ["How old?"]},
        shown_at=100.0,
    )
    if close:
        recorder.close(PROFILE)
    return recorder


def test_load_case_reads_back_recorded_case(storage_dir):
    recorder = record_case("aaaa0001")

    case = load_case(recorder.case_id)
    assert case["case_id"] == recorder.case_id
    assert case["ended_at"] is not None
    assert case["top_cause"] == MALARIA
    assert case["metadata"] == PROFILE
    [chunk] = case["chunks"]
    assert chunk["transcript"] == "fever for three days"
    assert chunk["original_transcript"] == "homa kwa siku tatu"
    assert chunk["annotations"] == [{"text": "fever", "start": 0, "end": 5,
                                     "curie": "mesh:D005334", "name": "Fever"}]
    assert case["transcripts"] == {"en": "fever for three days\n",
                                   "sw": "homa kwa siku tatu\n"}
    [inference] = case["inference"]
    assert inference["questions"] == ["How old?"]


def test_list_cases_skips_empty_cases_newest_first(storage_dir):
    older = record_case("aaaa0001")
    CaseRecorder("bbbb0002", 0, {}).close()
    newer = record_case("cccc0003")

    cases = list_cases()
    assert [c["case_id"] for c in cases] == [newer.case_id, older.case_id]
    assert cases[0]["chunk_count"] == 1
    assert cases[0]["inference_count"] == 1
    assert cases[0]["language"] == "sw"
    started = datetime.fromisoformat(cases[0]["started_at"])
    assert started.utcoffset() is not None
    assert started == datetime.fromisoformat(newer.manifest["started_at"]).astimezone()


def test_list_cases_carries_the_user(storage_dir):
    recorder = record_case("aaaa0001", close=False)
    recorder.close({}, {"name": "Amina", "id": "CHW-7"})
    [case] = list_cases()
    assert case["user"] == {"name": "Amina", "id": "CHW-7"}


def test_audio_without_frames_counts_as_none(storage_dir, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__STORE__AUDIO", "true")
    reload_settings()
    silent = record_case("aaaa0001")
    spoken = CaseRecorder("bbbb0002", 0, {})
    spoken.write_audio(b"\x00\x01" * 1600)
    spoken.close()

    assert load_case(silent.case_id)["has_audio"] is False
    assert case_audio_path(silent.case_id) is None
    assert case_audio_path(spoken.case_id) == spoken.case_dir / "audio.wav"


def test_unclosed_case_keeps_what_was_written(storage_dir):
    recorder = record_case("aaaa0001", close=False)
    with open(recorder.case_dir / "chunks.jsonl", "a") as f:
        f.write('{"chunk_id": "c2", "text": "cut sh')

    case = load_case(recorder.case_id)
    recorder.close()
    assert case["ended_at"] is None
    assert [c["chunk_id"] for c in case["chunks"]] == ["c1"]
    assert case["metadata"] == PROFILE


def test_items_not_stored_load_as_none(storage_dir, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__STORE__INFERENCE", "false")
    reload_settings()
    recorder = record_case("aaaa0001")

    case = load_case(recorder.case_id)
    assert case["inference"] is None
    assert case["top_cause"] is None
    assert len(case["chunks"]) == 1


def test_unknown_or_unsafe_case_ids_are_rejected(storage_dir):
    recorder = record_case("aaaa0001")
    assert load_case("../" + recorder.case_id) is None
    assert load_case("no-such-case") is None
    assert case_audio_path(recorder.case_id) is None


def test_case_endpoints_are_off_unless_browsable(storage_dir):
    record_case("aaaa0001")
    client = TestClient(server.app)
    assert client.get("/cases").status_code == 404
    assert client.get("/settings").json()["cases_browsable"] is False


def test_local_browsing_serves_only_this_machine(storage_dir, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__BROWSE", "local")
    reload_settings()
    recorder = record_case("aaaa0001")
    local = TestClient(server.app, client=("127.0.0.1", 50000))
    remote = TestClient(server.app, client=("192.168.1.20", 50000))

    assert local.get("/settings").json()["cases_browsable"] is True
    assert local.get(f"/cases/{recorder.case_id}").status_code == 200
    assert remote.get("/settings").json()["cases_browsable"] is False
    assert remote.get("/cases").status_code == 404
    assert remote.get(f"/cases/{recorder.case_id}").status_code == 404


def test_case_endpoints_serve_stored_cases(storage_dir, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__BROWSE", "true")
    monkeypatch.setenv("CODA_STORAGE__STORE__AUDIO", "true")
    reload_settings()
    closed = CaseRecorder("aaaa0001", 0, {})
    closed.write_audio(b"\x00\x01" * 1600)
    closed.write_chunk("c1", 0.0, "fever for three days", [], {})
    closed.close()
    recording = CaseRecorder("bbbb0002", 0, {})
    recording.write_chunk("c1", 0.0, "she had a cough", [], {})
    monkeypatch.setattr(server, "active_inference_sessions",
                        [SimpleNamespace(recorder=recording)])
    client = TestClient(server.app)

    cases = {c["case_id"]: c for c in client.get("/cases").json()}
    assert cases[closed.case_id]["in_progress"] is False
    assert cases[recording.case_id]["in_progress"] is True

    case = client.get(f"/cases/{closed.case_id}").json()
    assert case["chunks"][0]["transcript"] == "fever for three days"
    assert client.get("/cases/no-such-case").status_code == 404

    audio = client.get(f"/cases/{closed.case_id}/audio")
    assert audio.status_code == 200
    assert audio.headers["content-type"] == "audio/wav"
    assert client.get(f"/cases/{recording.case_id}/audio").status_code == 404
    recording.close()


def test_settings_report_storage_methods(storage_dir, monkeypatch):
    client = TestClient(server.app)
    reported = client.get("/settings").json()
    assert reported["storage_enabled"] is True
    assert reported["cases_browsable"] is False
    assert reported["storage_audio"] is False
    assert reported["storage_notes"] is True

    monkeypatch.setenv("CODA_STORAGE__BROWSE", "true")
    monkeypatch.setenv("CODA_STORAGE__STORE__AUDIO", "true")
    monkeypatch.setenv("CODA_STORAGE__STORE__NOTES", "false")
    reload_settings()
    reported = client.get("/settings").json()
    assert reported["cases_browsable"] is True
    assert reported["storage_audio"] is True
    assert reported["storage_notes"] is False

    monkeypatch.setenv("CODA_STORAGE__STORE__NOTES", "true")

    monkeypatch.setenv("CODA_STORAGE__ENABLED", "false")
    reload_settings()
    reported = client.get("/settings").json()
    assert reported["storage_audio"] is False
    assert reported["storage_notes"] is False


class ClosingWebSocket(DummyWebSocket):
    """Accepts, then disconnects on the first receive."""

    async def accept(self):
        pass

    async def receive(self) -> dict:
        return {"type": "websocket.disconnect", "code": 1000}


@pytest.fixture
def idle_transcription(offline_server, monkeypatch):
    async def wait_forever(websocket, queue, inference_session):
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "consume_transcripts", wait_forever)


async def test_session_message_carries_case_id(storage_dir, idle_transcription):
    websocket = ClosingWebSocket()
    await server.websocket_endpoint(websocket)

    [case_dir] = case_dirs(storage_dir)
    assert websocket.messages[0]["type"] == "session"
    assert websocket.messages[0]["case_id"] == case_dir.name
    manifest = json.loads((case_dir / "manifest.json").read_text())
    assert manifest["ended_at"] is not None


async def test_session_message_has_no_case_id_without_storage(idle_transcription):
    websocket = ClosingWebSocket()
    await server.websocket_endpoint(websocket)
    assert websocket.messages[0]["case_id"] is None


async def test_reset_tells_the_client_its_new_case(storage_dir, offline_server):
    websocket = DummyWebSocket()
    session = server.InferenceSessionCoordinator(websocket, "session-a")
    await session.start_case()
    first_case = session.recorder.case_id

    await session.invalidate("reset")

    assert websocket.messages[-1] == {
        "type": "session",
        "session_id": "session-a",
        "session_generation": 1,
        "case_id": session.recorder.case_id,
        "revision": 1,
    }
    assert session.recorder.case_id != first_case
    session.end_case()


def edit_manifest(case_dir, **changes):
    path = case_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(changes)
    path.write_text(json.dumps(manifest))
    return manifest


def test_reopened_case_appends_a_segment(storage_dir):
    first = record_case("aaaa0001")
    second = CaseRecorder("bbbb0002", 0, {"language": "en"}, case_id=first.case_id)
    second.write_audio(b"\x00\x01")
    second.write_chunk("c2", 2.0, "then a cough", [], {})
    second.write_inference({"chunk_id": "c2"}, {"causes": {"icd10:B54": MALARIA}},
                           shown_at=200.0)
    second.close(PROFILE)

    case_dir = first.case_dir
    assert second.case_dir == case_dir
    assert second.segment == 1
    chunks = read_jsonl(case_dir / "chunks.jsonl")
    assert [(c["chunk_id"], c["segment"]) for c in chunks] == [("c1", 0), ("c2", 1)]
    assert (case_dir / "transcript_en.txt").read_text() == \
        "fever for three days\nthen a cough\n"
    assert len(read_jsonl(case_dir / "inference.jsonl")) == 2
    assert [t["kind"] for t in read_jsonl(case_dir / "timing.jsonl")] == \
        ["chunk", "inference", "chunk", "inference"]

    manifest = json.loads((case_dir / "manifest.json").read_text())
    first_segment, second_segment = manifest["segments"]
    assert first_segment["session_id"] == "aaaa0001"
    assert second_segment["session_id"] == "bbbb0002"
    assert second_segment["run_info"] == {"language": "en"}
    assert manifest["run_info"] == {"language": "sw"}
    assert manifest["pauses"] == [{"paused_at": first_segment["ended_at"],
                                   "resumed_at": second_segment["started_at"],
                                   "gap": True}]
    assert manifest["ended_at"] == second_segment["ended_at"]
    assert [p["part"] for p in load_case(first.case_id)["segments"]] == [0, 1]


def test_duration_leaves_out_the_time_between_segments(storage_dir):
    first = record_case("aaaa0001")
    started = datetime.now() - timedelta(hours=1)
    ended = (started + timedelta(seconds=30)).isoformat()
    segment = json.loads((first.case_dir / "manifest.json").read_text())["segments"][0]
    edit_manifest(first.case_dir, started_at=started.isoformat(), ended_at=ended,
                  segments=[{**segment, "started_at": started.isoformat(),
                             "ended_at": ended}])
    second = CaseRecorder("bbbb0002", 0, {}, case_id=first.case_id)
    second.write_audio(b"\x00\x01")
    second.close()

    assert load_case(first.case_id)["duration_s"] == 30


def test_case_recorded_before_segments_reopens_as_its_second(storage_dir):
    first = record_case("aaaa0001")
    manifest = json.loads((first.case_dir / "manifest.json").read_text())
    del manifest["segments"]
    (first.case_dir / "manifest.json").write_text(json.dumps(manifest))
    assert [p["part"] for p in load_case(first.case_id)["segments"]] == [0]

    second = CaseRecorder("bbbb0002", 0, {}, case_id=first.case_id)
    second.write_audio(b"\x00\x01")
    second.close()

    reopened = json.loads((first.case_dir / "manifest.json").read_text())
    assert [s["session_id"] for s in reopened["segments"]] == ["aaaa0001", "bbbb0002"]
    assert reopened["segments"][0]["ended_at"] == manifest["ended_at"]


def test_reopening_a_crashed_case_closes_it_at_its_last_write(storage_dir):
    crashed = record_case("aaaa0001")
    paused_at = datetime.now().isoformat()
    segment = json.loads((crashed.case_dir / "manifest.json").read_text())["segments"][0]
    edit_manifest(crashed.case_dir, ended_at=None,
                  pauses=[{"paused_at": paused_at, "resumed_at": None}],
                  segments=[{**segment, "ended_at": None}])
    with open(crashed.case_dir / "chunks.jsonl", "a") as f:
        f.write('{"chunk_id": "c2", "text": "cut sh')
    last_write = datetime.fromtimestamp(
        max(p.stat().st_mtime for p in crashed.case_dir.iterdir())).isoformat()

    reopened = CaseRecorder("bbbb0002", 0, {}, case_id=crashed.case_id)
    reopened.write_audio(b"\x00\x01")
    reopened.write_chunk("c3", 3.0, "she had a cough", [], {})
    reopened.close()

    manifest = json.loads((crashed.case_dir / "manifest.json").read_text())
    assert manifest["segments"][0]["ended_at"] == last_write
    pause, gap = manifest["pauses"]
    assert pause == {"paused_at": paused_at, "resumed_at": last_write}
    assert gap["paused_at"] == last_write
    assert [c["chunk_id"] for c in load_case(crashed.case_id)["chunks"]] == ["c1", "c3"]


def test_segment_that_received_no_audio_is_dropped(storage_dir, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__STORE__AUDIO", "true")
    reload_settings()
    first = record_case("aaaa0001")
    before = json.loads((first.case_dir / "manifest.json").read_text())

    CaseRecorder("bbbb0002", 0, {}, case_id=first.case_id).close()

    after = json.loads((first.case_dir / "manifest.json").read_text())
    assert after["segments"] == before["segments"]
    assert after["pauses"] == before["pauses"] == []
    assert after["ended_at"] == before["ended_at"]
    assert not (first.case_dir / "audio_1.wav").exists()


def test_case_audio_is_kept_and_served_per_part(storage_dir, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__BROWSE", "true")
    monkeypatch.setenv("CODA_STORAGE__STORE__AUDIO", "true")
    reload_settings()
    first = CaseRecorder("aaaa0001", 0, {})
    first.write_audio(b"\x00\x01" * 1600)
    first.write_chunk("c1", 0.0, "fever for three days", [], {})
    first.close()
    second = CaseRecorder("bbbb0002", 0, {}, case_id=first.case_id)
    second.write_audio(b"\x00\x01" * 3200)
    second.close()
    client = TestClient(server.app)

    case = client.get(f"/cases/{first.case_id}").json()
    assert [p["audio_s"] for p in case["segments"]] == [0.1, 0.2]
    assert case_audio_path(first.case_id) == first.case_dir / "audio.wav"
    assert case_audio_path(first.case_id, 1) == first.case_dir / "audio_1.wav"
    response = client.get(f"/cases/{first.case_id}/audio?part=1")
    assert response.status_code == 200
    with wave.open(io.BytesIO(response.content)) as wav:
        assert wav.getnframes() == 3200
    assert client.get(f"/cases/{first.case_id}/audio?part=2").status_code == 404


class RefusedWebSocket(ClosingWebSocket):
    def __init__(self):
        super().__init__()
        self.close_code = None

    async def close(self, code: int = 1000):
        self.close_code = code


class ScriptedWebSocket(DummyWebSocket):
    def __init__(self, messages: list[dict]):
        super().__init__()
        self.incoming = list(messages)

    async def receive(self) -> dict:
        return self.incoming.pop(0)


async def test_connection_continues_a_stored_case(storage_dir, offline_server,
                                                  monkeypatch):
    async def hear_audio(websocket, queue, inference_session):
        inference_session.recorder.write_audio(b"\x00\x01")
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "consume_transcripts", hear_audio)
    first = record_case("aaaa0001")
    websocket = ClosingWebSocket()
    await server.websocket_endpoint(websocket, case_id=first.case_id,
                                    revision=1)

    assert case_dirs(storage_dir) == [first.case_dir]
    assert websocket.messages[0]["case_id"] == first.case_id
    manifest = json.loads((first.case_dir / "manifest.json").read_text())
    assert len(manifest["segments"]) == 2
    assert manifest["ended_at"] is not None


async def test_continuing_an_unknown_case_starts_a_new_one(storage_dir,
                                                           idle_transcription):
    websocket = ClosingWebSocket()
    await server.websocket_endpoint(websocket, case_id="no-such-case")

    [case_dir] = case_dirs(storage_dir)
    assert websocket.messages[0]["case_id"] == case_dir.name


async def test_case_being_recorded_is_not_continued(storage_dir, idle_transcription,
                                                    monkeypatch):
    monkeypatch.setattr(server, "CASE_RELEASE_WAIT_S", 0.2)
    live = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    await live.start_case()
    monkeypatch.setattr(server, "active_inference_sessions", {live})

    websocket = RefusedWebSocket()
    await server.websocket_endpoint(websocket, case_id=live.recorder.case_id)

    assert websocket.close_code == server.RECORDING_REFUSED_CLOSE_CODE
    [error] = websocket.messages
    assert error["type"] == "error" and error["fatal"] is True
    assert error["reason"] == "in_use"
    assert server.active_inference_sessions == {live}
    live.end_case()


async def test_recordings_beyond_the_limit_are_refused(storage_dir,
                                                       idle_transcription,
                                                       monkeypatch):
    monkeypatch.setenv("CODA_APP__MAX_RECORDINGS", "1")
    reload_settings()
    live = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    await live.start_case()
    monkeypatch.setattr(server, "active_inference_sessions", {live})

    websocket = RefusedWebSocket()
    await server.websocket_endpoint(websocket)

    assert websocket.close_code == server.RECORDING_REFUSED_CLOSE_CODE
    [error] = websocket.messages
    assert error["reason"] == "busy" and error["fatal"] is True
    assert server.active_inference_sessions == {live}
    assert case_dirs(storage_dir) == [live.recorder.case_dir]
    live.end_case()


async def test_case_released_while_waiting_is_continued(storage_dir,
                                                        idle_transcription,
                                                        monkeypatch):
    live = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    await live.start_case()
    case_id = live.recorder.case_id
    monkeypatch.setattr(server, "active_inference_sessions", {live})

    async def stop_shortly():
        await asyncio.sleep(0.3)
        await live.invalidate("disconnect")

    stopping = asyncio.create_task(stop_shortly())
    websocket = ClosingWebSocket()
    await server.websocket_endpoint(websocket, case_id=case_id, revision=1)
    await stopping

    assert websocket.messages[0]["case_id"] == case_id
    assert case_dirs(storage_dir) == [storage_dir / case_id]


async def test_disconnect_releases_the_case_before_resetting_inference(
        storage_dir, offline_server, monkeypatch):
    session = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    await session.start_case()
    monkeypatch.setattr(server, "active_inference_sessions", {session})
    recording_during_reset = []

    async def fake_reset(session_id, generation):
        recording_during_reset.append(server._recording_case_ids())

    monkeypatch.setattr(server, "_reset_inference_session", fake_reset)
    await session.invalidate("disconnect")

    assert recording_during_reset == [set()]


async def test_seed_is_kept_by_a_new_case_only(storage_dir, offline_server):
    seed = {"type": "websocket.receive",
            "text": json.dumps({"type": "seed", "text": "fever for three days"})}
    disconnect = {"type": "websocket.disconnect", "code": 1000}

    new = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    await new.start_case()
    with pytest.raises(WebSocketDisconnect):
        await server.capture_audio(ScriptedWebSocket([seed, disconnect]),
                                   asyncio.Queue(), new)
    case_id = new.recorder.case_id
    new.end_case()

    reopened = server.InferenceSessionCoordinator(DummyWebSocket(), "bbbb0002")
    assert await reopened.continue_case(case_id, 1) is None
    with pytest.raises(WebSocketDisconnect):
        await server.capture_audio(ScriptedWebSocket([seed, disconnect]),
                                   asyncio.Queue(), reopened)
    reopened.end_case()

    assert new.seed == reopened.seed == "fever for three days"
    [chunk] = load_case(case_id)["chunks"]
    assert chunk["imported"] is True
    assert chunk["transcript"] == "fever for three days"


NOTE = {"filename": "referral.txt", "text": "Fever and convulsions."}
LAB = {"filename": "lab.pdf", "text": "Malaria RDT positive."}


def write_note_inference(recorder: CaseRecorder, notes: list[dict]):
    recorder.write_inference(
        {"chunk_id": "note-1", "clinical_notes": notes},
        {"causes": {"icd10:B54": MALARIA}},
        shown_at=200.0,
    )


@pytest.fixture
def notes_inference(monkeypatch):
    async def fake_post(path, json):
        return FakeResponse({"chunk_id": json["chunk_id"],
                             "causes": {"icd10:B54": MALARIA}})

    monkeypatch.setattr(server, "inference_client",
                        SimpleNamespace(post=fake_post))


async def run_notes(**request) -> dict:
    return await server.set_clinical_notes(
        server.ClinicalNotesRequest(notes=[NOTE], **request))


def test_note_text_is_kept_only_when_stored(storage_dir, monkeypatch):
    with_text = CaseRecorder("bbbb0002", 0, {})
    write_note_inference(with_text, [NOTE])
    with_text.close()
    monkeypatch.setenv("CODA_STORAGE__STORE__NOTES", "false")
    reload_settings()
    without_text = CaseRecorder("aaaa0001", 0, {})
    write_note_inference(without_text, [NOTE])
    without_text.close()

    [record] = read_jsonl(without_text.case_dir / "inference.jsonl")
    assert record["source"] == "clinical_note"
    assert record["notes"] == [{"filename": "referral.txt"}]
    [record] = read_jsonl(with_text.case_dir / "inference.jsonl")
    assert record["notes"] == [NOTE]


TRANSCRIBED = {"filename": "visit.m4a", "text": "I have a cough.",
               "original_text": "Ndzi na xikhohlola.", "transcribed": True,
               "language": "ts", "transcriber_backend": "whisper-livekit",
               "transcriber_model": "coda-tso-turbo"}


def test_transcribed_note_keeps_its_original_only_when_stored(
        storage_dir, monkeypatch):
    with_text = CaseRecorder("bbbb0002", 0, {})
    write_note_inference(with_text, [TRANSCRIBED])
    with_text.close()
    monkeypatch.setenv("CODA_STORAGE__STORE__NOTES", "false")
    reload_settings()
    without_text = CaseRecorder("aaaa0001", 0, {})
    write_note_inference(without_text, [TRANSCRIBED])
    without_text.close()

    [record] = read_jsonl(with_text.case_dir / "inference.jsonl")
    assert record["notes"] == [TRANSCRIBED]
    [record] = read_jsonl(without_text.case_dir / "inference.jsonl")
    assert record["notes"] == [
        {key: value for key, value in TRANSCRIBED.items()
         if key not in ("text", "original_text")}]


def test_untranslated_note_is_stored_as_such(storage_dir):
    note = {**TRANSCRIBED, "translation_failed": True}
    recorder = CaseRecorder("cccc0003", 0, {})
    write_note_inference(
        recorder, [server.ClinicalNote(**note).model_dump()])
    recorder.close()
    [record] = read_jsonl(recorder.case_dir / "inference.jsonl")
    assert record["notes"] == [note]


async def test_inference_reads_only_the_english_of_notes(
        storage_dir, offline_server, monkeypatch):
    sent = []

    async def fake_post(path, json):
        sent.append(json["clinical_notes"])
        return FakeResponse({"chunk_id": json["chunk_id"], "causes": {}})

    monkeypatch.setattr(server, "inference_client",
                        SimpleNamespace(post=fake_post))
    result = await server.set_clinical_notes(
        server.ClinicalNotesRequest(notes=[TRANSCRIBED]))
    assert sent == [[{"filename": "visit.m4a", "text": "I have a cough."}]]
    assert load_case(result["case_id"])["notes"] == [TRANSCRIBED]


def test_cases_report_what_they_were_inferred_from(storage_dir, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__STORE__NOTES", "true")
    reload_settings()
    recorded = record_case("aaaa0001")
    from_notes = CaseRecorder("bbbb0002", 0, {})
    write_note_inference(from_notes, [NOTE])
    write_note_inference(from_notes, [NOTE, LAB])
    from_notes.close()

    sources = {c["case_id"]: c["sources"] for c in list_cases()}
    assert sources == {
        recorded.case_id: ["recording"],
        from_notes.case_id: ["clinical_note"],
    }
    assert load_case(from_notes.case_id)["notes"] == [NOTE, LAB]
    assert load_case(recorded.case_id)["notes"] == []


def test_segment_without_audio_keeps_no_wav(storage_dir, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__STORE__AUDIO", "true")
    reload_settings()
    recorder = CaseRecorder("aaaa0001", 0, {}, kind="notes")
    recorder.close()

    manifest = json.loads((recorder.case_dir / "manifest.json").read_text())
    assert manifest["segments"][0]["audio"] is None
    assert not (recorder.case_dir / "audio.wav").exists()


async def test_notes_without_a_session_are_stored_in_a_new_case(
        storage_dir, offline_server, notes_inference, monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__STORE__AUDIO", "true")
    reload_settings()
    result = await run_notes()

    [case_dir] = case_dirs(storage_dir)
    assert result["case_id"] == case_dir.name
    assert result["source"] == "clinical_note"
    assert result["causes"] == {"icd10:B54": MALARIA}
    case = load_case(result["case_id"])
    assert case["sources"] == ["clinical_note"]
    assert case["notes"] == [NOTE]
    assert case["has_audio"] is False
    assert not (case_dir / "audio.wav").exists()


async def test_notes_on_a_notes_case_join_it(storage_dir, offline_server,
                                             notes_inference):
    first = await run_notes()
    case_dir = storage_dir / first["case_id"]
    before = json.loads((case_dir / "manifest.json").read_text())

    second = await run_notes(case_id=first["case_id"],
                             revision=first["revision"])

    assert second["case_id"] == first["case_id"]
    assert case_dirs(storage_dir) == [case_dir]
    after = json.loads((case_dir / "manifest.json").read_text())
    assert after["segments"] == before["segments"]
    case = load_case(first["case_id"])
    assert [r["source"] for r in case["inference"]] == \
        ["clinical_note", "clinical_note"]
    assert case["sources"] == ["clinical_note"]


async def test_notes_cannot_join_a_recorded_case(storage_dir, offline_server,
                                                 notes_inference):
    stored = record_case("aaaa0001")

    with pytest.raises(HTTPException) as refused:
        await run_notes(case_id=stored.case_id)

    assert refused.value.status_code == 409
    assert load_case(stored.case_id)["sources"] == ["recording"]


async def test_notes_cannot_join_a_case_being_recorded(
        storage_dir, offline_server, notes_inference, monkeypatch):
    live = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    await live.start_case()
    monkeypatch.setattr(server, "active_inference_sessions", {live})

    with pytest.raises(HTTPException) as refused:
        await run_notes(case_id=live.recorder.case_id)

    assert refused.value.status_code == 409
    assert case_dirs(storage_dir) == [live.recorder.case_dir]
    live.end_case()


async def test_notes_case_is_not_continued(storage_dir, idle_transcription,
                                           notes_inference, monkeypatch):
    monkeypatch.setattr(server, "active_inference_sessions", set())
    from_notes = await run_notes()

    websocket = RefusedWebSocket()
    await server.websocket_endpoint(websocket, case_id=from_notes["case_id"])

    assert websocket.close_code == server.RECORDING_REFUSED_CLOSE_CODE
    [error] = websocket.messages
    assert error["fatal"] is True
    assert error["reason"] == "clinical_note"
    assert server.active_inference_sessions == set()
    assert load_case(from_notes["case_id"])["sources"] == ["clinical_note"]


async def test_notes_are_not_stored_without_storage(offline_server,
                                                    notes_inference, tmp_path,
                                                    monkeypatch):
    monkeypatch.setenv("CODA_STORAGE__OUTPUT_DIR", str(tmp_path))
    reload_settings()
    result = await run_notes()

    assert result["case_id"] is None
    assert list(tmp_path.iterdir()) == []


def test_load_case_shows_last_edit_then_later_chunks(storage_dir):
    recorder = record_case("aaaa0001", close=False)
    recorder.write_chunk("c2", 2.0, "then a cough", [], {})
    recorder.write_edit("e1", "c1", "fever for three days",
                        "fever for four days", [], live=True)
    recorder.write_edit("e2", "c1", "fever for four days",
                        "fever for five days", [], live=True)
    recorder.close(PROFILE)

    case = load_case(recorder.case_id)
    assert [c["transcript"] for c in case["chunks"]] == \
        ["fever for five days", "then a cough"]
    assert case["chunks"][0]["chunk_id"] == "c1"
    assert case["chunk_count"] == 2
    assert [e["edit_id"] for e in case["edits"]] == ["e1", "e2"]


@pytest.mark.asyncio
async def test_edit_after_recording_infers_and_is_stored(offline_server,
                                                         storage_dir,
                                                         monkeypatch):
    recorder = record_case("aaaa0001")
    posted = []

    async def fake_post(path, json):
        posted.append((path, json["text"], json["annotations"]))
        return FakeResponse({"causes": {"icd10:A41.9": SEPSIS}})

    monkeypatch.setattr(server, "inference_client",
                        SimpleNamespace(post=fake_post))
    monkeypatch.setattr(server, "grounder", SimpleNamespace(
        annotate=lambda text: [FakeAnnotation("fever")]))
    monkeypatch.setattr(server, "display_annotations", lambda anns: [])
    result = await server.edit_transcript(server.TranscriptEditRequest(
        before="fever for three days", transcript=" fever for  five days ",
        shown_through="c1", case_id=recorder.case_id, revision=1))

    assert result["transcript"] == "fever for five days"
    assert result["inference"]["causes"] == {"icd10:A41.9": SEPSIS}
    assert posted == [("/infer", "fever for five days", [{"text": "fever"}])]
    case = load_case(recorder.case_id)
    assert case["chunks"][0]["transcript"] == "fever for five days"
    assert case["top_cause"] == SEPSIS
    assert len(case["segments"]) == 1
    [edit] = case["edits"]
    assert edit["before"] == "fever for three days"
    assert edit["after"] == "fever for five days"
    assert edit["through"] == "c1"
    assert edit["live"] is False
    assert edit["user"] == {}
    assert case["inference"][-1]["edit_id"] == edit["edit_id"]


def test_each_write_is_a_logged_revision(storage_dir):
    first = record_case("aaaa0001")
    second = CaseRecorder("bbbb0002", 0, {}, case_id=first.case_id,
                          kind="edit")
    second.close(PROFILE, {"name": "Ana", "id": "7"})

    case = load_case(first.case_id)
    assert (first.revision, second.revision, case["revision"]) == (1, 2, 2)
    assert [(r["revision"], r["kind"]) for r in case["revisions"]] == \
        [(1, "recording"), (2, "edit")]
    assert "metadata" not in case["revisions"][1]
    assert case["revisions"][1]["user"] == {"name": "Ana", "id": "7"}


async def test_continuing_a_changed_case_is_refused(storage_dir,
                                                    idle_transcription):
    stored = record_case("aaaa0001")

    websocket = RefusedWebSocket()
    await server.websocket_endpoint(websocket, case_id=stored.case_id,
                                    revision=0)

    [error] = websocket.messages
    assert error["reason"] == "changed"
    assert load_case(stored.case_id)["revision"] == 1


async def test_edit_of_a_changed_case_is_refused(offline_server, storage_dir):
    stored = record_case("aaaa0001")

    with pytest.raises(HTTPException) as refused:
        await server.edit_transcript(server.TranscriptEditRequest(
            before="fever for three days", transcript="fever for five days",
            case_id=stored.case_id, revision=0))

    assert refused.value.status_code == 409
    assert load_case(stored.case_id)["edits"] == []


def test_metadata_edit_is_a_logged_revision(storage_dir):
    stored = record_case("aaaa0001")
    client = TestClient(server.app)
    older = {"profile": {"age": {"value": 4, "unit": "years"}}}
    url = f"/cases/{stored.case_id}/metadata"

    saved = client.post(url, json={"revision": 1, "metadata": older,
                                   "user": {"name": "Ana", "id": "7"}})
    unchanged = client.post(url, json={"revision": 2, "metadata": older})
    stale = client.post(url, json={"revision": 1, "metadata": PROFILE})

    assert saved.json() == {"revision": 2}
    assert unchanged.json() == {"revision": 2}
    assert stale.status_code == 409
    case = load_case(stored.case_id)
    assert case["metadata"]["profile"]["age"]["value"] == 4
    edit = case["revisions"][-1]
    assert (edit["revision"], edit["kind"]) == (2, "metadata")
    assert edit["metadata"]["before"]["profile"]["age"]["value"] == 3
    assert edit["user"] == {"name": "Ana", "id": "7"}


def test_new_case_is_listed_before_anything_is_recorded(storage_dir):
    response = TestClient(server.app).post(
        "/cases", json={"metadata": NEW_CASE, "user": {"name": "Ana"}})

    case_id = response.json()["case_id"]
    assert response.json()["revision"] == 1
    [listed] = list_cases()
    assert listed["case_id"] == case_id
    assert listed["duration_s"] == 0
    case = load_case(case_id)
    assert case["metadata"]["profile"]["age"]["value"] == 3
    assert case["user"]["name"] == "Ana"
    assert [(r["revision"], r["kind"]) for r in case["revisions"]] == \
        [(1, "created")]


def test_recording_into_a_new_case_counts_only_the_recording(storage_dir):
    case_id = TestClient(server.app).post("/cases", json=NEW_CASE_REQUEST) \
        .json()["case_id"]
    created = (datetime.now() - timedelta(hours=1)).isoformat()
    edit_manifest(storage_dir / case_id, started_at=created, ended_at=created)

    recorder = CaseRecorder("aaaa0001", 0, {}, case_id=case_id)
    recorder.write_audio(b"\x00\x01")
    recorder.write_chunk("c1", 1.0, "fever", [], {})
    recorder.close()

    case = load_case(case_id)
    assert case["started_at"] == datetime.fromisoformat(created) \
        .astimezone().isoformat()
    assert case["duration_s"] == 0
    assert [p["part"] for p in case["segments"]] == [0]
    assert case["revision"] == 2


def test_new_case_stays_empty_when_nothing_is_recorded(storage_dir):
    case_id = TestClient(server.app).post("/cases", json=NEW_CASE_REQUEST) \
        .json()["case_id"]
    before = json.loads((storage_dir / case_id / "manifest.json").read_text())

    CaseRecorder("aaaa0001", 0, {}, case_id=case_id).close()

    after = json.loads((storage_dir / case_id / "manifest.json").read_text())
    assert after["segments"] == after["pauses"] == []
    assert after["ended_at"] == before["ended_at"]


def test_new_case_refuses_a_taken_case_id(storage_dir):
    client = TestClient(server.app)
    created = client.post("/cases", json={"metadata": {"case_id": "CODA-001"}})
    taken = client.post("/cases", json={"metadata": {"case_id": " coda-001"}})

    assert created.status_code == 200
    assert taken.status_code == 409
    assert client.post("/case-ids", json={"case_id": "CODA-001"}).json() == \
        {"taken": True}
    assert client.post("/case-ids", json={"case_id": "CODA-002"}).json() == \
        {"taken": False}
    assert client.post("/cases", json={}).status_code == 422
    assert client.post("/cases", json={"metadata": {"case_id": " "}}) \
        .status_code == 422
    assert len(list_cases()) == 1


def test_new_case_needs_storage():
    assert TestClient(server.app).post("/cases", json={}).status_code == 404


def test_metadata_of_a_case_being_recorded_is_not_saved(storage_dir,
                                                        monkeypatch):
    live = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    live.recorder = record_case("aaaa0001")
    monkeypatch.setattr(server, "active_inference_sessions", {live})

    response = TestClient(server.app).post(
        f"/cases/{live.recorder.case_id}/metadata", json={"metadata": {}})

    assert response.status_code == 409


def test_settings_are_refused_while_recording(monkeypatch):
    client = TestClient(server.app)
    live = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    monkeypatch.setattr(server, "active_inference_sessions", {live})
    assert client.post("/settings", json={}).status_code == 409
    monkeypatch.setattr(server, "active_inference_sessions", set())
    assert client.post("/settings", json={}).status_code == 200


async def test_reinference_is_stored_with_the_new_profile(
        offline_server, storage_dir, monkeypatch):
    stored = record_case("aaaa0001")
    older = {"profile": {"age": {"value": 4, "unit": "years"}}}

    async def fake_post(path, json):
        return FakeResponse({"chunk_id": json["chunk_id"],
                             "causes": {"icd10:A41.9": SEPSIS}})

    monkeypatch.setattr(server, "inference_client",
                        SimpleNamespace(post=fake_post))
    result = await server.reinfer(server.ReinferRequest(
        transcript="fever for three days", case_id=stored.case_id,
        revision=1, metadata=older))

    assert result["revision"] == 2
    case = load_case(stored.case_id)
    assert case["top_cause"] == SEPSIS
    assert case["inference"][-1]["metadata"]["profile"]["age"]["value"] == 4
    assert case["metadata"]["profile"]["age"]["value"] == 4
    assert case["revisions"][-1]["kind"] == "inference"
    assert case["edits"] == []


async def test_unreadable_case_frees_its_recording_slot(storage_dir,
                                                        idle_transcription,
                                                        monkeypatch):
    stored = record_case("aaaa0001")
    (stored.case_dir / "manifest.json").write_text("{")
    monkeypatch.setattr(server, "active_inference_sessions", set())

    with pytest.raises(ValueError):
        await server.websocket_endpoint(RefusedWebSocket(),
                                        case_id=stored.case_id, revision=1)

    assert server.active_inference_sessions == set()


async def test_reset_racing_a_disconnect_leaves_no_open_case(
        offline_server, storage_dir, monkeypatch):
    async def slow_run_info():
        await asyncio.sleep(0.05)
        return {}

    monkeypatch.setattr(server, "_run_info", slow_run_info)
    session = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    await session.start_case()
    monkeypatch.setattr(server, "active_inference_sessions", {session})
    reset = asyncio.create_task(
        server.reset_session(server.ResetRequest(session_id="aaaa0001")))
    await asyncio.sleep(0.01)
    await session.invalidate("disconnect")
    await reset

    assert session.recorder is None
    for case_dir in case_dirs(storage_dir):
        manifest = json.loads((case_dir / "manifest.json").read_text())
        assert manifest["ended_at"] is not None


async def test_text_grounded_across_a_reset_is_dropped(offline_server,
                                                       storage_dir,
                                                       monkeypatch):
    def slow_annotate(text):
        time.sleep(0.1)
        return []

    monkeypatch.setattr(server, "grounder",
                        SimpleNamespace(annotate=slow_annotate))
    session = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    await session.start_case()
    event = SimpleNamespace(id="c1", timestamp=0.0, text="old case words")
    committed = asyncio.create_task(
        server._handle_committed(session, event, direct_translate=False))
    sentence = asyncio.create_task(server._flush_sentence(
        session, ("maneno ya zamani", ["c2"], 0.0), session.resets))
    await asyncio.sleep(0.02)
    await session.invalidate("reset")

    assert await committed is None
    assert await sentence is None
    assert load_case(session.recorder.case_id)["chunks"] == []
    session.end_case()


async def test_live_edit_of_a_case_left_by_a_reset_is_refused(
        offline_server, storage_dir, monkeypatch):
    session = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    await session.start_case()
    old_case = session.recorder.case_id
    await session.invalidate("reset")
    monkeypatch.setattr(server, "active_inference_sessions", {session})

    with pytest.raises(HTTPException) as refused:
        await server.edit_transcript(server.TranscriptEditRequest(
            before="old case words", transcript="old case edited",
            session_id="aaaa0001", case_id=old_case))

    assert refused.value.status_code == 409
    assert session.seed is None
    session.end_case()


def test_write_without_a_revision_is_refused(storage_dir):
    stored = record_case("aaaa0001")
    response = TestClient(server.app).post(
        f"/cases/{stored.case_id}/metadata", json={"metadata": {}})
    assert response.status_code == 409
    assert load_case(stored.case_id)["revision"] == 1


async def test_edit_of_a_case_still_recording_is_refused(
        offline_server, storage_dir, monkeypatch):
    monkeypatch.setattr(server, "CASE_RELEASE_WAIT_S", 0.2)
    live = server.InferenceSessionCoordinator(DummyWebSocket(), "aaaa0001")
    await live.start_case()
    monkeypatch.setattr(server, "active_inference_sessions", {live})

    async def fake_post(path, json):
        return FakeResponse({"chunk_id": json["chunk_id"], "causes": {}})

    monkeypatch.setattr(server, "inference_client",
                        SimpleNamespace(post=fake_post))
    with pytest.raises(HTTPException) as refused:
        await server.edit_transcript(server.TranscriptEditRequest(
            before="fever", transcript="fever for days",
            case_id=live.recorder.case_id, revision=1))

    assert refused.value.status_code == 409
    live.end_case()


async def test_recording_is_refused_while_settings_change(
        storage_dir, idle_transcription, monkeypatch):
    monkeypatch.setattr(server, "active_inference_sessions", set())
    monkeypatch.setattr(server, "settings_changing", True)

    websocket = RefusedWebSocket()
    await server.websocket_endpoint(websocket)

    [error] = websocket.messages
    assert error["reason"] == "busy"
    assert server.active_inference_sessions == set()


async def test_case_numbers_are_held_across_restarts(storage_dir,
                                                     monkeypatch):
    monkeypatch.setattr(server, "last_issued_case_number", 0)
    CaseRecorder("a", 0, {}).close({"case_id": "coda-004"})
    assert await server.next_case_id() == {"case_id": "CODA-005"}
    monkeypatch.setattr(server, "last_issued_case_number", 0)
    assert await server.next_case_id() == {"case_id": "CODA-006"}


async def test_typed_case_ids_are_held_and_checked(storage_dir, monkeypatch):
    monkeypatch.setattr(server, "last_issued_case_number", 0)
    CaseRecorder("a", 0, {}).close({"case_id": "CODA-002"})
    held = server.CaseIdRequest(case_id="CODA-009")

    assert await server.hold_case_id(held) == {"taken": False}
    assert await server.hold_case_id(
        server.CaseIdRequest(case_id=" coda-002 ")) == {"taken": True}
    assert await server.next_case_id() == {"case_id": "CODA-010"}
