# Fine-tuning speech and translation for African languages

Scripts to fine-tune Whisper large-v3-turbo and translation models for
Xitsonga (`ts`), Zulu (`zu`), Sesotho (`st`) and Twi (`tw`), and to test them
the way the live app runs them. Jobs in `cluster/` run on Slurm, the usage of
each is at the top of its file.

## Speech

1. `cluster/setup.sbatch` and `cluster/download.sbatch` install the
   environment and download the data: African Next Voices, WAXAL, and the
   OpenSLR 28 room responses and noises.
2. `cluster/train_asr.sbatch` runs `train_asr.py`, which adds simulated rooms,
   noise and second voices (`audio.py`), then `eval_asr.py`.
3. `to_mlx.py` converts a checkpoint for Macs.
4. `stream_narratives.py` plays our narratives through CODA's WhisperLiveKit
   backend at real speed. `stream_recording.py` does it for one recording and
   also translates it.

`scoring.py` reports word error rate, the same rate with word splits ignored,
the same rate with one differing letter in five also accepted, and character
error rate. The third can forgive a real error, so it is a lower bound.

## Translation

1. `mt_sources.py` collects speech transcripts, `cluster/teach.sbatch`
   translates them with several models, and `cluster/transcribe.sbatch`
   transcribes their audio in simulated rooms to get realistic errors.
2. `cluster/interviews.sbatch` writes invented interview passages in English,
   translates them, and checks them by translating back.
3. `cluster/train_mt.sbatch` runs `train_mt.py` on these and on SMOL.
4. `mt_inputs.py` builds the test set, `cluster/translate.sbatch` runs a model
   on it, `score_mt.py` prints chrF, and `cluster/judge.sbatch` counts the
   clinical facts that survive.
