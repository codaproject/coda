"""Benchmark ASR engines on the Twi COD clips, with untuned Whisper as a
baseline. The Omnilingual engines need their own environment, see README.md.
"""
import os

from engines import make_faster_whisper, make_hf_ctc, make_hf_whisper, \
    make_mms, make_omniasr
from run_benchmark import main_for

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

MMS_REPO = "facebook/mms-1b-all"

# Same weights as ghananlpcommunity/whisper-large-v3-turbo-akan-ct2
WAXAL_TURBO = "fiifinketia/whisper-large-v3-turbo-akan"

WHISPER_FINETUNES = {
    "gha-twi-small": "teckedd/gha-whisper-small-twi-v6",
    "giftmark-akan-small": "GiftMark/akan-whisper-model",
}

CTC_FINETUNES = {
    "asr-africa-akan-xlsr": "asr-africa/wav2vec2-xls-r-akan-50-hours",
    "ghananlp-w2v-bert-twi": "ghananlpcommunity/w2v-bert-2.0_twi_alpha_v1",
    "dondo-w2v-bert-twi": "teckedd/gha-dondo-w2v-bert-twi-v2",
}

# Saved with transformers 5; 4.x needs this override to load their processors
WAXAL_WHISPER = "waxal-benchmarking/whisper-small-waxal-aka"
WAXAL_MMS = "waxal-benchmarking/mms-300m-waxal-aka"
WAXAL_PROCESSOR = {"extra_special_tokens": {}}

OMNI_CARDS = {
    "omniasr-llm-300m": "omniASR_LLM_300M",
    "omniasr-llm-3b": "omniASR_LLM_3B",
}
# Omnilingual has no twi_Latn code
OMNI_LANG = "aka_Latn"

BASELINE_WHISPER = ("large-v3-turbo", "large-v3")


def build_engines(args):
    engines = {"mms-1b-all": lambda: make_mms(MMS_REPO, args.language,
                                              args.device)}
    # Whisper has no Twi token, so these auto-detect the language
    engines["waxal-akan-turbo"] = \
        lambda: make_faster_whisper(WAXAL_TURBO, None, args.fw_device,
                                    args.compute_type,
                                    condition_on_previous_text=False)
    for name, repo in WHISPER_FINETUNES.items():
        engines[name] = lambda repo=repo: make_hf_whisper(repo, args.device)
    for name, repo in CTC_FINETUNES.items():
        engines[name] = lambda repo=repo: make_hf_ctc(repo, args.device)
    engines["waxal-whisper-small"] = lambda: make_hf_whisper(
        WAXAL_WHISPER, args.device, processor_kwargs=WAXAL_PROCESSOR)
    engines["waxal-mms-300m"] = lambda: make_hf_ctc(
        WAXAL_MMS, args.device, processor_kwargs=WAXAL_PROCESSOR)
    for name, card in OMNI_CARDS.items():
        engines[name] = \
            lambda card=card: make_omniasr(card, OMNI_LANG, args.device)
    for size in BASELINE_WHISPER:
        engines[f"whisper-{size}"] = lambda size=size: \
            make_faster_whisper(size, None, args.fw_device, args.compute_type,
                                condition_on_previous_text=False)
    return engines


def main():
    return main_for("tw", build_engines)


if __name__ == "__main__":
    main()
