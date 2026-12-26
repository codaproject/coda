"""Changes to how MLX Whisper decodes a buffer of audio.

MLX Whisper is the engine WhisperLiveKit runs on Apple Silicon. It decodes a
buffer, checks the result, and decodes the buffer again at a higher
temperature when the text is too repetitive or the model too unsure. The
functions here change how often it retries, which decode it returns, and what
it does with audio left after the last word.
"""
import logging
import math
import threading

logger = logging.getLogger(__name__)

# Temperatures a buffer is decoded at: the first one, then the next ones in
# turn while a decode fails the check
TEMPERATURES = (0.0, 0.2, 0.4)
# MLX Whisper's check of a decode, which CODA leaves at its defaults: the
# text is too repetitive above the first, the model unsure below the second
MAX_COMPRESSION_RATIO = 2.4
MIN_AVG_LOGPROB = -1.0
SAMPLE_RATE = 16000
# Decodes of the buffer a thread is transcribing, and whether the one it got
# back stopped at the token limit
DECODES = threading.local()


def limit_retries(asr):
    """Retry a failed decode of an MLX LocalAgreement ASR twice, not five times.

    Each retry can take as long as a decode that runs to the token limit, and
    the transcript waits for all of them.
    """
    decode = asr.model

    def wrapper(audio, **kwargs):
        return decode(audio, temperature=TEMPERATURES, **kwargs)

    asr.model = wrapper


def decode_in_one_pass(asr):
    """Don't decode the audio after the last word of a buffer separately.

    With word timing on, MLX Whisper decodes what follows the last word again
    as a buffer of its own, even when it lasts a hundredth of a second, and
    makes up text for it. With a silence threshold it moves on to the next
    window instead, unless the remaining audio is longer than the threshold.
    The threshold also decides which improbable words to drop for the silence
    around them. No silence is longer or shorter than NaN.

    A decode that stopped at the token limit is continued from its last word,
    which is incomplete and timed to last until the end of the audio.
    """
    decode = asr.model

    def wrapper(audio, **kwargs):
        segments, start = [], 0
        while True:
            DECODES.cut_off = False
            result = decode(audio[int(start * SAMPLE_RATE):],
                            hallucination_silence_threshold=math.nan,
                            **kwargs)
            words = []
            for segment in result["segments"]:
                words += segment.get("words", [])
                for part in (segment, *segment.get("words", [])):
                    part["start"] += start
                    part["end"] += start
            segments += result["segments"]
            if not DECODES.cut_off or not words or words[-1]["start"] <= start:
                return {**result, "segments": segments}
            start = words[-1]["start"]
            for segment in result["segments"]:
                segment["words"] = [word for word in segment.get("words", [])
                                    if word["start"] < start]

    asr.model = wrapper


def best_decode(results):
    """Return the most probable decode among those that are not repetitive.

    When all are repetitive, return the most probable of them, which is the
    choice faster-whisper makes when every decode of a buffer fails.
    """
    varied = [result for result in results
              if result.compression_ratio <= MAX_COMPRESSION_RATIO]
    return max(varied or results, key=lambda result: result.avg_logprob)


def keep_best_decode():
    """Have MLX Whisper return its best decode of a buffer when all fail.

    It returns the last one instead, the one at the highest temperature. Also
    notes whether the decode stopped at the token limit without repeating
    itself, so there is speech left to decode.
    """
    from mlx_whisper.whisper import Whisper
    decode = Whisper.decode
    if getattr(decode, "keeps_best", False):
        return

    def wrapper(self, mel, options, **kwargs):
        result = decode(self, mel, options, **kwargs)
        if isinstance(result, list):
            return result
        if options.temperature == TEMPERATURES[0]:
            DECODES.results = []
        results = getattr(DECODES, "results", [])
        results.append(result)
        failed = result.compression_ratio > MAX_COMPRESSION_RATIO \
            or result.avg_logprob < MIN_AVG_LOGPROB
        if failed and options.temperature == TEMPERATURES[-1]:
            result = best_decode(results)
            logger.debug("Kept the decode at temperature %.1f of %d that "
                         "failed", result.temperature, len(results))
        DECODES.cut_off = len(result.tokens) >= self.dims.n_text_ctx // 2 \
            and result.compression_ratio <= MAX_COMPRESSION_RATIO
        return result

    wrapper.keeps_best = True
    Whisper.decode = wrapper
