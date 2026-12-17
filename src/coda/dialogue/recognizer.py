"""Recognize an enrolled speaker in interview audio.

Each stretch of audio is labeled as the enrolled speaker (the interviewer) or
as anyone else. With a cohort of other voices, scores are AS-normalized so
that a threshold of 0 works across speakers and sessions. Without a cohort,
the threshold is set from the scores themselves: Otsu's method over a whole
recording, or two-means over the utterances seen so far when streaming.
"""
__all__ = ["SpeakerProfile", "build_speaker_profile", "recognize",
           "StreamingSpeakerRecognizer"]

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from coda.dialogue.embedder import DEFAULT_MODEL


class SpeakerProfile:
    """The mean voice embedding of an enrolled speaker."""

    def __init__(self, name, embedding, model_version, enrollment_wavs,
                 created):
        self.name = name
        self.embedding = embedding
        self.model_version = model_version
        self.enrollment_wavs = enrollment_wavs
        self.created = created

    @property
    def centroid(self):
        return np.asarray(self.embedding, dtype=np.float32)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(vars(self), indent=2))

    @classmethod
    def load(cls, path):
        """Load a profile, which must come from the current embedder."""
        profile = cls(**json.loads(Path(path).read_text()))
        if profile.model_version != DEFAULT_MODEL:
            raise ValueError(
                f"Profile {profile.name!r} was built with "
                f"{profile.model_version}, but the current embedder is "
                f"{DEFAULT_MODEL}. Enroll again from the stored audio: "
                f"{profile.enrollment_wavs}")
        return profile


def build_speaker_profile(name, wav_paths, embedder):
    """Return the profile of a speaker from recordings of their voice."""
    embeds = np.stack([embedder.embed_enrollment(p) for p in wav_paths])
    centroid = embeds.mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    return SpeakerProfile(
        name=name, embedding=centroid.tolist(), model_version=DEFAULT_MODEL,
        enrollment_wavs=[str(p) for p in wav_paths],
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def as_norm(scores, embeds, centroid, cohort, topk=10):
    """Return scores normalized against the closest voices of a cohort."""
    topk = min(topk, len(cohort))
    # How the enrolled speaker scores against the cohort
    e_scores = np.sort(cohort @ centroid)[::-1][:topk]
    e_mu, e_sd = e_scores.mean(), e_scores.std() + 1e-6
    # How each window scores against the cohort
    c = np.sort(embeds @ cohort.T, axis=1)[:, ::-1][:, :topk]
    t_mu, t_sd = c.mean(axis=1), c.std(axis=1) + 1e-6
    return 0.5 * ((scores - e_mu) / e_sd + (scores - t_mu) / t_sd)


def two_means_threshold(values, iters=20):
    """Return the midpoint between the means of two clusters of values.

    Unlike Otsu's method this works on a handful of values.
    """
    v = np.sort(np.asarray(values, dtype=float))
    if len(v) < 2:
        return float(v[0]) if len(v) else 0.0
    c0, c1 = v[0], v[-1]
    for _ in range(iters):
        mid = (c0 + c1) / 2
        left, right = v[v < mid], v[v >= mid]
        if not len(left) or not len(right):
            break
        nc0, nc1 = left.mean(), right.mean()
        if nc0 == c0 and nc1 == c1:
            break
        c0, c1 = nc0, nc1
    return float((c0 + c1) / 2)


def otsu_threshold(values, bins=64):
    """Return the Otsu threshold of a bimodal histogram of values."""
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = hist.cumsum()
    total = w0[-1]
    if total == 0:
        return float(np.median(values))
    mean_cum = (hist * centers).cumsum()
    w1 = total - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = mean_cum / w0
        mu1 = (mean_cum[-1] - mean_cum) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2
    between[~np.isfinite(between)] = 0
    return float(centers[np.argmax(between)])


def smooth(labels, k=5):
    """Median filter boolean labels over an odd window of k."""
    if k <= 1 or len(labels) < k:
        return labels
    pad = k // 2
    padded = np.pad(labels.astype(float), pad, mode="edge")
    return np.array([np.median(padded[i:i + k])
                     for i in range(len(labels))]) >= 0.5


def recognize(wav_path, profile, embedder, cohort=None, rate=4.0,
              threshold=None, smooth_k=5):
    """Label the windows of a recording and merge them into segments.

    Return the segments (start, end, is_interviewer, score), the windows
    (time, score, raw_cosine, is_interviewer) and the threshold. Scores are
    AS-normalized with a cohort, with a default threshold of 0. Without a
    cohort they are cosine similarities, with the Otsu threshold by default.
    """
    embeds, times = embedder.embed_windows(wav_path, rate=rate)
    raw = embeds @ profile.centroid
    if cohort is not None and len(cohort):
        scores = as_norm(raw, embeds, profile.centroid, cohort)
        default_threshold = 0.0
    else:
        scores = raw
        default_threshold = otsu_threshold(scores)
    if threshold is None:
        threshold = default_threshold
    labels = smooth(scores >= threshold, k=smooth_k)

    windows = [{"time": float(t), "score": float(s), "raw_cosine": float(r),
                "is_interviewer": bool(label)}
               for t, s, r, label in zip(times, scores, raw, labels)]

    # Segment boundaries are midway between window centers
    if len(times) > 1:
        bounds = np.concatenate([[0.0], (times[:-1] + times[1:]) / 2,
                                 [times[-1]]])
    else:
        bounds = np.array([0.0, float(times[-1]) + 1])
    segments = []
    for i, label in enumerate(labels):
        if segments and segments[-1]["is_interviewer"] == bool(label):
            segments[-1]["end"] = float(bounds[i + 1])
            segments[-1]["score"] = float(
                (segments[-1]["score"] + scores[i]) / 2)
        else:
            segments.append({"start": float(bounds[i]),
                             "end": float(bounds[i + 1]),
                             "is_interviewer": bool(label),
                             "score": float(scores[i])})
    return segments, windows, float(threshold)


class StreamingSpeakerRecognizer:
    """Label utterances one at a time as they are spoken.

    The threshold is set again over all utterances so far after each one, so
    that it adapts to the voices in the interview. Until there are
    ``min_chunks`` utterances whose scores span at least ``min_range``,
    utterances are not labeled.
    """

    def __init__(self, profile, embedder, min_chunks=4, min_range=0.08):
        self.centroid = profile.centroid
        self.embedder = embedder
        self.min_chunks = min_chunks
        self.min_range = min_range
        self.embeds = []
        self.threshold = None

    def reset(self):
        self.embeds = []
        self.threshold = None

    def _label(self, score):
        if self.threshold is None:
            return None
        return bool(score >= self.threshold)

    def add_chunk(self, audio):
        """Label a finished utterance and use it to set the threshold.

        Return is_interviewer (None while there is no threshold), the
        utterance's score and the threshold.
        """
        self.embeds.append(self.embedder.embed_chunk(audio))
        scores = np.stack(self.embeds) @ self.centroid
        score = float(scores[-1])
        if len(scores) >= self.min_chunks and \
                np.ptp(scores) >= self.min_range:
            self.threshold = two_means_threshold(scores)
        return {"is_interviewer": self._label(score), "score": score,
                "threshold": self.threshold}

    def provisional(self, audio):
        """Label an unfinished utterance with the current threshold."""
        score = float(self.embedder.embed_chunk(audio) @ self.centroid)
        return {"is_interviewer": self._label(score), "score": score,
                "threshold": self.threshold}
