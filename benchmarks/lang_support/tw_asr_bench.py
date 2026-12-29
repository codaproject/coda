"""Benchmark ASR engines on the Twi COD clips, with untuned Whisper as a
baseline. The Omnilingual and Qwen3-ASR engines need their own
environments, see README.md.
"""
import os

from engines import make_faster_whisper, make_hf_ctc, make_hf_whisper, \
    make_kasa42, make_mms, make_omniasr, make_qwen_asr, make_seamless
from run_benchmark import main_for

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

MMS_REPO = "facebook/mms-1b-all"

# Same weights as ghananlpcommunity/whisper-large-v3-turbo-akan-ct2
WAXAL_TURBO = "fiifinketia/whisper-large-v3-turbo-akan"

WHISPER_FINETUNES = {
    "gha-twi-small": "teckedd/gha-whisper-small-twi-v6",
    "giftmark-akan-small": "GiftMark/akan-whisper-model",
    "simba-w": "UBC-NLP/Simba-W",
}

CTC_FINETUNES = {
    "asr-africa-akan-xlsr": "asr-africa/wav2vec2-xls-r-akan-50-hours",
    "ghananlp-w2v-bert-twi": "ghananlpcommunity/w2v-bert-2.0_twi_alpha_v1",
    "dondo-w2v-bert-twi": "teckedd/gha-dondo-w2v-bert-twi-v2",
    "aaw-akan-w2v2": "abiawilliamsa/Akan-ASR-AAW-0.2387",
    "farmerline-akan-w2v-bert": "Farmerline-DCS-HCI25/akan_wav2bert",
    "simba-x": "UBC-NLP/Simba-X",
}

# Southern Ghana multilingual model, steered to Asante Twi by its prefix
DONDO_SOUTH = "KhayaAI/w2v-bert-ada_ewe_fat_fra_gaa_nzi_twi_en"
DONDO_ASANTE_TWI = 2

KASA42 = "ghananlpcommunity/kasa42-asr"

# DONDO, KASA-42 and the Qwen3-ASR fine-tunes were trained on single Bible
# verses and do better on short windows. The Qwen ones otherwise stop after
# the first sentence.
VERSE_WINDOW_SEC = 10

QWEN_FINETUNES = {
    "qwen3-asr-asante-twi": "dicksonsarpong9/qwen3-asr-asante-twi",
    "qwen3-asr-akuapem-twi": "ghananlpcommunity/qwen3-asr-akuapem-twi",
    "qwen3-asr-0.6b-ghana":
        "ghananlpcommunity/qwen3-asr-0.6b-ghana-twi-ewe-dagbani",
}

SIMBA_S = "UBC-NLP/Simba-S"

# Saved with transformers 5; 4.x needs this override to load their processors
WAXAL_WHISPER = "waxal-benchmarking/whisper-small-waxal-aka"
WAXAL_MMS = "waxal-benchmarking/mms-300m-waxal-aka"
WAXAL_PROCESSOR = {"extra_special_tokens": {}}

OMNI_CARDS = {
    "omniasr-llm-300m": "omniASR_LLM_300M",
    "omniasr-llm-3b": "omniASR_LLM_3B",
    "omniasr-ctc-1b": "omniASR_CTC_1B",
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
    engines["dondo-southern-ghana"] = lambda: make_hf_ctc(
        DONDO_SOUTH, args.device, language_prefix=DONDO_ASANTE_TWI,
        window_sec=VERSE_WINDOW_SEC)
    engines["kasa42"] = lambda: make_kasa42(KASA42, VERSE_WINDOW_SEC)
    for name, repo in QWEN_FINETUNES.items():
        engines[name] = lambda repo=repo: make_qwen_asr(
            repo, args.device, window_sec=VERSE_WINDOW_SEC)
    engines["simba-s"] = lambda: make_seamless(SIMBA_S, args.device)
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
