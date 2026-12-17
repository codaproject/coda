"""Twi dataset loading and scoring normalization."""
import re
import unicodedata

from dataset_io import match_recordings, read_references

# MMS has an Akan adapter, not a Twi one
ASR_LANGUAGE = "aka"

# Narratives spell lri as Iri, e.g. "Case id_Iri_1_tw.docx"
NAME = re.compile(r"case id_(iri|lri|malaria|diarrhea)_(\d+)_tw")
SPELLINGS = {"iri": "lri"}

# Dropped so n'ano and nano match
APOSTROPHES = "'’"

ZERO_WIDTH = "\u200b"


def normalize(text, strip_accents=False):
    """Lowercase, drop tone marks, apostrophes and punctuation; keep hyphens.

    Tone marks are always dropped, as the narratives use them inconsistently
    (Na, Ná). ɛ and ɔ are letters and are kept.
    """
    text = unicodedata.normalize("NFD", text.replace(ZERO_WIDTH, "").lower())
    text = "".join(char for char in text
                   if unicodedata.category(char) != "Mn"
                   and char not in APOSTROPHES)
    text = "".join(
        char if char == "-" or not unicodedata.category(char).startswith("P")
        else " " for char in text
    )
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def case_id(path):
    match = NAME.fullmatch(path.stem.lower())
    if not match:
        raise ValueError(f"Unrecognized file name {path.name}")
    cause, index = match.groups()
    return f"{SPELLINGS.get(cause, cause)}_{index}"


def load_samples(directory):
    references = read_references(
        directory / "references" / "cases_tw.json", ("tw_narrative",)
    )
    return match_recordings(directory / "audio", references, case_id)
