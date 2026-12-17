import numpy as np
import pytest

from coda.dialogue.recognizer import SpeakerProfile, \
    StreamingSpeakerRecognizer, otsu_threshold, smooth, two_means_threshold
from coda.dialogue.embedder import DEFAULT_MODEL


class FakeEmbedder:
    def embed_chunk(self, audio):
        v = np.asarray(audio, dtype=np.float32)
        return v / np.linalg.norm(v)


def profile(embedding=(1.0, 0.0)):
    return SpeakerProfile("interviewer", list(embedding), DEFAULT_MODEL, [],
                          "2026-12-16")


def test_thresholds_split_two_clusters():
    values = [0.1, 0.12, 0.15, 0.8, 0.82, 0.85]
    assert 0.15 < two_means_threshold(values) < 0.8
    assert 0.15 < otsu_threshold(values) < 0.8
    assert two_means_threshold([0.3]) == 0.3


def test_smooth_removes_flicker():
    labels = np.array([True, True, False, True, True, False, False, False])
    assert smooth(labels, k=3).tolist() == \
        [True, True, True, True, True, False, False, False]


def test_streaming_labels_after_enough_utterances():
    recognizer = StreamingSpeakerRecognizer(profile(), FakeEmbedder(),
                                            min_chunks=4)
    first = recognizer.add_chunk([1.0, 0.1])
    assert first["is_interviewer"] is None
    for audio in ([0.1, 1.0], [1.0, 0.0], [0.0, 1.0]):
        result = recognizer.add_chunk(audio)
    assert result["is_interviewer"] is False
    assert recognizer.add_chunk([1.0, 0.05])["is_interviewer"] is True
    assert recognizer.provisional([0.05, 1.0])["is_interviewer"] is False
    recognizer.reset()
    assert recognizer.provisional([1.0, 0.0])["is_interviewer"] is None


def test_profile_round_trip(tmp_path):
    path = tmp_path / "profile.json"
    profile((0.6, 0.8)).save(path)
    loaded = SpeakerProfile.load(path)
    assert loaded.name == "interviewer"
    assert np.allclose(loaded.centroid, [0.6, 0.8])


def test_profile_from_other_model_refused(tmp_path):
    path = tmp_path / "profile.json"
    p = profile()
    p.model_version = "other-model"
    p.save(path)
    with pytest.raises(ValueError):
        SpeakerProfile.load(path)
