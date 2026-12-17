"""Pilot interviewer enrollment and recognition on a two-voice interview.

1. Enroll the interviewer from a read passage synthesized in their voice.
2. Build a cohort of other voices for AS-norm score normalization.
3. Recognize the interviewer in the interview against the stored profile.
4. Score the windows against the turn boundaries, from the per-turn audio
   in turns/ (NNN_interviewer.wav, NNN_interviewee.wav).

Needs macOS `say` and ffmpeg.

    python benchmarks/speaker_recognition/run_pilot.py \
        benchmarks/timing_eval/interviews/case_01
"""
import argparse
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from coda.dialogue.embedder import Embedder
from coda.dialogue.recognizer import recognize, build_speaker_profile

HERE = Path(__file__).parent

# The interviewer's voice in the interview
INTERVIEWER_VOICE = "Daniel"
# Other voices, without the interviewee's (Samantha)
COHORT_VOICES = ["Karen", "Moira", "Tessa", "Rishi", "Alex", "Fiona"]

# The opening of the Rainbow Passage
ENROLL_TEXT = (
    "When the sunlight strikes raindrops in the air, they act as a prism and "
    "form a rainbow. The rainbow is a division of white light into many "
    "beautiful colors. These take the shape of a long round arch, with its "
    "path high above, and its two ends apparently beyond the horizon. There "
    "is, according to legend, a boiling pot of gold at one end.")


def say_to_wav(text, voice, out_path):
    if out_path.exists():
        return
    aiff = out_path.with_suffix(".aiff")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(["ffmpeg", "-y", "-i", str(aiff), "-ar", "16000",
                    "-ac", "1", str(out_path)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    aiff.unlink(missing_ok=True)


def wav_duration(path):
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def ground_truth_segments(interview_dir):
    """Return (start, end, is_interviewer) of each turn."""
    segs, t = [], 0.0
    for turn in sorted((interview_dir / "turns").glob("*.wav")):
        dur = wav_duration(turn)
        segs.append((t, t + dur, "interviewer" in turn.stem))
        t += dur
    return segs


def truth_at(time, segs):
    for start, end, is_interviewer in segs:
        if start <= time < end:
            return is_interviewer
    return segs[-1][2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("interview_dir", type=Path,
                        help="Folder with interview.wav and turns/")
    args = parser.parse_args()

    enroll_dir = HERE / "enrollment_audio"
    for voice in [INTERVIEWER_VOICE] + COHORT_VOICES:
        say_to_wav(ENROLL_TEXT, voice, enroll_dir / f"{voice}.wav")

    embedder = Embedder()
    profile = build_speaker_profile(
        INTERVIEWER_VOICE, [str(enroll_dir / f"{INTERVIEWER_VOICE}.wav")],
        embedder)
    profile.save(HERE / "profiles" / f"{INTERVIEWER_VOICE.lower()}.json")
    cohort = np.stack([embedder.embed_enrollment(str(enroll_dir / f"{v}.wav"))
                       for v in COHORT_VOICES])

    interview_wav = str(args.interview_dir / "interview.wav")
    segs_norm, win_norm, thr_norm = recognize(interview_wav, profile,
                                              embedder, cohort=cohort)
    _, win_raw, thr_raw = recognize(interview_wav, profile, embedder)

    gt = ground_truth_segments(args.interview_dir)
    print(f"Interview: {gt[-1][1]:.1f}s, {len(gt)} turns "
          f"({sum(s[2] for s in gt)} interviewer)")
    for name, windows, thr in [("Cosine + Otsu", win_raw, thr_raw),
                               ("AS-norm + 0", win_norm, thr_norm)]:
        truth = [truth_at(w["time"], gt) for w in windows]
        correct = sum(w["is_interviewer"] == t for w, t in zip(windows, truth))
        tp = sum(w["is_interviewer"] and t for w, t in zip(windows, truth))
        tn = sum(not w["is_interviewer"] and not t
                 for w, t in zip(windows, truth))
        print(f"{name}: threshold {thr:+.3f}, "
              f"accuracy {correct / len(windows):.1%}, "
              f"interviewer recall {tp / sum(truth):.1%}, "
              f"other recall {tn / (len(truth) - sum(truth)):.1%}")

    out = HERE / "pilot_results.json"
    out.write_text(json.dumps({
        "threshold_raw": thr_raw, "threshold_asnorm": thr_norm,
        "windows_asnorm": win_norm,
        "segments_asnorm": segs_norm,
        "ground_truth": [{"start": s, "end": e, "is_interviewer": i}
                         for s, e, i in gt],
    }, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
