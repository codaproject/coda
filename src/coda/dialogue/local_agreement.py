"""LocalAgreement that commits words with speech on both sides of them.

WhisperLiveKit decodes its audio buffer again and again and commits the words
two decodes in a row agree on. Decodes follow each other within a fraction of
a second, so they agree on words at the very end of the buffer, where Whisper
is least accurate. The buffer is also cut right after the last committed word,
which leaves the next decodes without anything before the speech they hear.
"""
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


class LookaheadBuffer(HypothesisBuffer):
    """Commits agreed words that end before `horizon`."""
    horizon = 0

    def insert(self, new_tokens, offset):
        """Take the words of a decode that follow the committed ones.

        Word times shift between decodes, so the split is where the words
        before it match the last committed ones, near the time they ended.
        """
        words = [word.with_offset(offset) for word in new_tokens]
        last = [word.text for word in self.committed_in_buffer[-3:]]

        def distance(k):
            times = [w.end for w in words[k - 1:k]] if k else []
            times += [w.start for w in words[k:k + 1]]
            return min(abs(t - self.last_committed_time) for t in times)

        def matches(k):
            before = [word.text for word in words[max(k - 3, 0):k]]
            return sum(a == b for a, b in zip(last[::-1], before[::-1]))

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
        self.decoded = 0
        return super().start_silence()

    def process_iter(self):
        """Return the newly committed words and the time decoded up to."""
        end = self.get_audio_buffer_end_time()
        held, self.held = list(self.held), ()
        if len(self.audio_buffer) - self.decoded < STEP * self.SAMPLING_RATE:
            return held, end
        self.decoded = len(self.audio_buffer)
        words = self.asr.ts_words(self.asr.transcribe(
            self.audio_buffer, init_prompt=self.prompt()[0]))
        buffer = self.transcript_buffer
        buffer.horizon = end - LOOKAHEAD
        buffer.insert(words, self.buffer_time_offset)
        latest = buffer.new
        committed = buffer.flush()
        if len(self.audio_buffer) > MAX_BUFFER * self.SAMPLING_RATE:
            cut = buffer.horizon - CONTEXT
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

    def finish(self):
        self.decoded = 0
        committed, end = self.process_iter()
        return committed + self.transcript_buffer.buffer, end
