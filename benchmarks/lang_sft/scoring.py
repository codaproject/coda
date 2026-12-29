"""Score transcripts in languages without one standard way of spelling.

Three error rates, from strict to lenient:
- wer counts every word that is not spelled the same.
- spacing ignores where words are split, as in "swi nga" and "swinga".
- spelling also accepts one differing letter in five. Words under five
  letters must match, since many of them mark negation or tense.
cer compares letters only, without spaces.
"""
import re
import unicodedata

from rapidfuzz.distance import Levenshtein

# Most adjacent words joined on either side when matching across spaces
MAX_JOIN = 4


def normalize(text):
    """Lowercase, drop tone marks, apostrophes and punctuation."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^\w\s]", " ", re.sub("['’]", "", text)).split())


def same(a, b, tolerance):
    if a == b:
        return True
    allowed = int(max(len(a), len(b)) * tolerance)
    return allowed > 0 and Levenshtein.distance(
        a, b, score_cutoff=allowed) <= allowed


def word_errors(reference, hypothesis, joins=1, tolerance=0):
    """Return the word edit distance under the given leniency."""
    r, h = reference.split(), hypothesis.split()
    distance = [list(range(len(h) + 1))]
    for i in range(1, len(r) + 1):
        row = [i]
        for j in range(1, len(h) + 1):
            best = min(distance[i - 1][j], row[j - 1],
                       distance[i - 1][j - 1]) + 1
            for a in range(1, min(joins, i) + 1):
                for b in range(1, min(joins, j) + 1):
                    if distance[i - a][j - b] < best and same(
                            "".join(r[i - a:i]), "".join(h[j - b:j]),
                            tolerance):
                        best = distance[i - a][j - b]
            row.append(best)
        distance.append(row)
    return distance[-1][-1]


def score(pairs):
    """Return pooled error rates of (reference, hypothesis) pairs."""
    pairs = [(normalize(r), normalize(h)) for r, h in pairs]
    words = sum(len(r.split()) for r, _ in pairs)
    letters = [(r.replace(" ", ""), h.replace(" ", "")) for r, h in pairs]
    return {"wer": sum(word_errors(r, h) for r, h in pairs) / words,
            "spacing": sum(word_errors(r, h, MAX_JOIN)
                           for r, h in pairs) / words,
            "spelling": sum(word_errors(r, h, MAX_JOIN, 0.2)
                            for r, h in pairs) / words,
            "cer": sum(Levenshtein.distance(r, h) for r, h in letters) /
            sum(len(r) for r, _ in letters)}
