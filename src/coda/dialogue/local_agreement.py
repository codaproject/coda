"""LocalAgreement that commits words with speech on both sides of them.

WhisperLiveKit decodes its audio buffer again and again and commits the words
two decodes in a row agree on. Decodes follow each other within a fraction of
a second, so they agree on words at the very end of the buffer, where Whisper
is least accurate. The buffer is also cut right after the last committed word,
which leaves the next decodes without anything before the speech they hear.

Whisper makes up text for audio without speech, so words are dropped where a
speech detector hears none. The detector is set to be sensitive, since missed
speech in a noisy room costs more than an invented word.
"""
import math

from faster_whisper.vad import VadOptions, get_speech_timestamps
from whisperlivekit.local_agreement.online_asr import HypothesisBuffer, \
    OnlineASRProcessor

# Seconds of audio that must follow a word before it is committed
LOOKAHEAD = 3
# Seconds of committed audio kept when the buffer is cut
CONTEXT = 8
# Seconds of audio at which the buffer is cut
MAX_BUFFER = 24
# Seconds of new audio to wait for between decodes
STEP = 1
SPEECH = VadOptions(threshold=0.15, neg_threshold=0.1,
                    min_silence_duration_ms=500, speech_pad_ms=300)


def letters(words):
    """Return the letters and digits of words, in lower case."""
    return "".join(char for word in words for char in word.text.lower()
                   if char.isalnum())


class LookaheadBuffer(HypothesisBuffer):
    """Commits agreed words that end before `horizon`."""
    horizon = 0

    def insert(self, new_tokens, offset):
        """Take the words of a decode that follow the committed ones.

        Word times shift between decodes, so the split is where the words
        before it match the last committed ones, near the time they ended.
        A word may be split in two in one decode and not in the next, so they
        also match when their letters are the same.
        """
        words = [word.with_offset(offset) for word in new_tokens]
        last = self.committed_in_buffer[-3:]

        def distance(k):
            times = [w.end for w in words[k - 1:k]] if k else []
            times += [w.start for w in words[k:k + 1]]
            return min(abs(t - self.last_committed_time) for t in times)

        def matches(k):
            before = words[max(k - 9, 0):k]
            same = sum(a.text == b.text
                       for a, b in zip(last[::-1], before[::-1]))
            return max(same, sum(letters(before).endswith(letters(last[i:]))
                                 for i in range(len(last))))

        near = [k for k in range(len(words) + 1) if words and distance(k) < 1]
        if near:
            split = max(near, key=lambda k: (matches(k), -distance(k)))
        else:
            split = sum(w.start < self.last_committed_time for w in words)
        self.new = words[split:]

    def flush(self, agreed=True):
        """Return the words to commit, whether agreed on or just the latest."""
        committed = []
        for i, word in enumerate(self.new):
            if word.end > self.horizon or agreed and (
                    i >= len(self.buffer)
                    or word.text != self.buffer[i].text):
                break
            committed.append(word)
        if committed:
            self.last_committed_time = committed[-1].end
            self.last_committed_word = committed[-1].text
        self.buffer = self.new[len(committed):]
        self.new = []
        self.committed_in_buffer.extend(committed)
        return committed


class ContextASRProcessor(OnlineASRProcessor):
    """Decodes a buffer that keeps speech before and after the new words."""

    # Words of a buffer dropped at a long silence, not returned yet
    held = ()

    def init(self, offset=None):
        if hasattr(self, "transcript_buffer"):
            self.held = [*self.held, *self.transcript_buffer.buffer]
        super().init(offset)
        self.transcript_buffer = LookaheadBuffer()
        self.transcript_buffer.last_committed_time = self.buffer_time_offset
        # Samples of the buffer in the last decode
        self.decoded = 0

    def start_silence(self):
        return self.process_iter(paused=True)

    def process_iter(self, paused=False):
        """Return the newly committed words and the time decoded up to.

        At a pause these are all the words not committed yet.
        """
        end = self.get_audio_buffer_end_time()
        held, self.held = list(self.held), ()
        new = len(self.audio_buffer) - self.decoded
        if not new or not paused and new < STEP * self.SAMPLING_RATE:
            # The last decode has all the words there are at a pause
            rest = self._commit_rest() if paused else []
            return held + rest, end
        self.decoded = len(self.audio_buffer)
        words = self._decode()
        buffer = self.transcript_buffer
        buffer.insert(words, self.buffer_time_offset)
        # A microphone never gives a second of zeros, a paused recording does
        paused = paused or not self.audio_buffer[-self.SAMPLING_RATE:].any()
        full = len(self.audio_buffer) > MAX_BUFFER * self.SAMPLING_RATE
        if len(buffer.new) < len(buffer.buffer) / 3:
            # Whisper got stuck, the decode before this one has the words
            if not paused and not full:
                return held, end
            buffer.new = buffer.buffer
        latest = buffer.new
        buffer.horizon = math.inf if paused else end - LOOKAHEAD
        committed = buffer.flush(agreed=not paused)
        if full:
            cut = end - LOOKAHEAD - CONTEXT
            if buffer.last_committed_time < cut:
                # Decodes that keep differing must not hold the audio back
                buffer.new = latest[len(committed):]
                committed += buffer.flush(agreed=False)
            # Between words if there are any before the cut
            self.chunk_at(max([w.end for w in buffer.committed_in_buffer
                               if w.end <= cut], default=cut))
            self.decoded = len(self.audio_buffer)
        self.committed.extend(committed)
        return held + committed, end

    def _commit_rest(self):
        """Return the words of the last decode that are not committed yet."""
        buffer = self.transcript_buffer
        buffer.horizon, buffer.new = math.inf, buffer.buffer
        committed = buffer.flush(agreed=False)
        self.committed.extend(committed)
        return committed

    def _decode(self):
        """Return the words of the buffer that are where there is speech."""
        speech = [(span["start"] / self.SAMPLING_RATE,
                   span["end"] / self.SAMPLING_RATE) for span in
                  get_speech_timestamps(self.audio_buffer, SPEECH)]
        if not speech:
            return []
        words = self.asr.ts_words(self.asr.transcribe(
            self.audio_buffer, init_prompt=self.prompt()[0]))
        return [word for word in words if any(
            word.start < end and word.end > start for start, end in speech)]

    def finish(self):
        return self.start_silence()
