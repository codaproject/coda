"""Engine factories shared by language-support benchmarks."""
import os
import subprocess
import tempfile
import wave

import numpy as np

SAMPLE_RATE = 16000
# Whisper encodes a fixed 30 second window
WHISPER_WINDOW_SEC = 30
# Chunks below this length carry no speech worth decoding
MIN_SAMPLES = SAMPLE_RATE // 10
# CTC over a whole clip at once is wasteful, so decode a window at a time
MMS_WINDOW_SEC = 30
# The Omnilingual pipeline rejects anything longer than 40 seconds
OMNI_CHUNK_SEC = 35
# Language prefix length in the DONDO model card example
DONDO_PREFIX_FRAMES = 1


def load_audio(path, sr=SAMPLE_RATE):
    """Decode any delivered format to mono float32 at sr via ffmpeg."""
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-i", str(path), "-f", "f32le", "-ac", "1",
         "-ar", str(sr), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def make_hf_whisper(repo, device, processor_repo=None, processor_kwargs=None):
    """Build a run(path) -> str closure over a Whisper checkpoint on the Hub.

    Takes no language, since a fine-tune for a language outside Whisper's own
    set has no token to force. Pass processor_repo for a checkpoint whose
    weights ship without tokenizer files.
    """
    import torch
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

    processor = AutoProcessor.from_pretrained(processor_repo or repo,
                                              **(processor_kwargs or {}))
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        repo, dtype=torch.float32).to(device).eval()
    model.generation_config.forced_decoder_ids = None

    def transcribe(path):
        audio = load_audio(path)
        window = WHISPER_WINDOW_SEC * SAMPLE_RATE
        texts = []
        for start in range(0, len(audio), window):
            chunk = audio[start:start + window]
            if len(chunk) < MIN_SAMPLES:
                continue
            features = processor(
                chunk, sampling_rate=SAMPLE_RATE,
                return_tensors="pt").input_features.to(device).to(model.dtype)
            with torch.no_grad():
                ids = model.generate(features, max_new_tokens=440)
            texts.append(processor.batch_decode(ids, skip_special_tokens=True)[0])
        return " ".join(texts)

    return transcribe


def make_whisper(size, language, device):
    import whisper

    model = whisper.load_model(size, device=device)

    def transcribe(path):
        return model.transcribe(
            str(path), language=language, fp16=(device != "cpu")
        )["text"]

    return transcribe


def make_faster_whisper(size, language, device, compute_type,
                        condition_on_previous_text=True):
    """Build a run(path) -> str closure over a CTranslate2 Whisper build.

    Turn off condition_on_previous_text for a checkpoint whose decode loops.
    """
    from faster_whisper import WhisperModel

    model = WhisperModel(size, device=device, compute_type=compute_type)

    def transcribe(path):
        segments, _ = model.transcribe(
            str(path), language=language,
            condition_on_previous_text=condition_on_previous_text)
        return " ".join(segment.text for segment in segments)

    return transcribe


def write_wav(path, audio):
    """Write mono float32 samples as 16 bit PCM."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def make_omniasr(card, language, device=None, chunk_sec=OMNI_CHUNK_SEC):
    """Build a run(path) -> str closure over an Omnilingual ASR checkpoint.

    The pipeline takes files and refuses audio past its length limit, so a clip
    is cut into windows and transcribed as one batch.
    """
    import torch
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    # The default bfloat16 has no accelerated path outside CUDA
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pipeline = ASRInferencePipeline(model_card=card, device=device, dtype=dtype)

    def transcribe(path):
        audio = load_audio(path)
        window = chunk_sec * SAMPLE_RATE
        with tempfile.TemporaryDirectory() as directory:
            chunks = []
            for start in range(0, len(audio), window):
                chunk = audio[start:start + window]
                if len(chunk) < MIN_SAMPLES:
                    continue
                name = os.path.join(directory, f"{start:09d}.wav")
                write_wav(name, chunk)
                chunks.append(name)
            texts = pipeline.transcribe(
                chunks, lang=[language] * len(chunks), batch_size=1)
        return " ".join(texts)

    return transcribe


def make_mms(repo, language, device):
    """Build a run(path) -> str closure over one MMS language adapter.

    The checkpoint holds a separate CTC head per language, so the head shipped
    in the base weights is replaced and its size deliberately mismatches.
    """
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    processor = AutoProcessor.from_pretrained(repo, target_lang=language)
    model = Wav2Vec2ForCTC.from_pretrained(
        repo, target_lang=language, ignore_mismatched_sizes=True
    ).to(device).eval()

    def transcribe(path):
        audio = load_audio(path)
        window = MMS_WINDOW_SEC * SAMPLE_RATE
        texts = []
        for start in range(0, len(audio), window):
            chunk = audio[start:start + window]
            if len(chunk) < MIN_SAMPLES:
                continue
            inputs = processor(chunk, sampling_rate=SAMPLE_RATE,
                               return_tensors="pt")
            with torch.no_grad():
                logits = model(inputs.input_values.to(device)).logits
            predicted = torch.argmax(logits, dim=-1)
            text = processor.batch_decode(predicted)[0]
            texts.append(text.replace(processor.tokenizer.unk_token, ""))
        return " ".join(texts)

    return transcribe


def make_hf_ctc(repo, device, processor_kwargs=None, language_prefix=None,
                window_sec=MMS_WINDOW_SEC):
    """Build a run(path) -> str closure over a CTC checkpoint on the Hub.

    A DONDO multilingual checkpoint selects its language from one-hot frames
    prepended to the features, so pass the language's index as language_prefix.
    """
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    processor = AutoProcessor.from_pretrained(repo, **(processor_kwargs or {}))
    model = AutoModelForCTC.from_pretrained(repo).to(device).eval()

    def transcribe(path):
        texts = []
        for chunk in windows(load_audio(path), window_sec):
            inputs = processor(chunk, sampling_rate=SAMPLE_RATE,
                               return_tensors="pt").to(device)
            if language_prefix is not None:
                features = inputs["input_features"]
                prefix = torch.zeros(1, DONDO_PREFIX_FRAMES,
                                     features.shape[-1], device=device)
                prefix[..., language_prefix] = 1.0
                inputs = {"input_features": torch.cat([prefix, features], 1)}
            with torch.no_grad():
                logits = model(**inputs).logits
            predicted = torch.argmax(logits, dim=-1)
            text = processor.batch_decode(predicted)[0]
            texts.append(text.replace(processor.tokenizer.unk_token, ""))
        return " ".join(texts)

    return transcribe


def windows(audio, seconds):
    """Yield consecutive windows of audio, skipping a too short tail."""
    size = seconds * SAMPLE_RATE
    for start in range(0, len(audio), size):
        chunk = audio[start:start + size]
        if len(chunk) >= MIN_SAMPLES:
            yield chunk


def make_kasa42(repo, window_sec=MMS_WINDOW_SEC):
    """Build a run(path) -> str closure over the KASA-42 ONNX export on CPU."""
    import json
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from transformers import SeamlessM4TFeatureExtractor

    extractor = SeamlessM4TFeatureExtractor.from_pretrained(
        repo, subfolder="export")
    session = onnxruntime.InferenceSession(
        hf_hub_download(repo, "export/kasa42_asr.int8.onnx"))
    with open(hf_hub_download(repo, "export/vocab.json")) as handle:
        vocab = json.load(handle)
    chars = {index: char for char, index in vocab["vocab"].items()
             if len(char) == 1}
    chars[vocab["space_id"]] = " "

    def transcribe(path):
        texts = []
        for chunk in windows(load_audio(path), window_sec):
            inputs = extractor(chunk, sampling_rate=SAMPLE_RATE,
                               return_tensors="np")
            logits, _, lengths = session.run(None, {
                "input_features": inputs["input_features"],
                "attention_mask": inputs["attention_mask"].astype(np.int64)})
            ids = logits[0, :lengths[0]].argmax(-1)
            # Greedy CTC: collapse repeats, then drop blanks
            kept = [index for n, index in enumerate(ids)
                    if (n == 0 or index != ids[n - 1])
                    and index != vocab["blank_id"]]
            texts.append("".join(chars.get(index, "") for index in kept))
        return " ".join(texts)

    return transcribe


def make_qwen_asr(repo, device, window_sec=None):
    """Build a run(path) -> str closure over a Qwen3-ASR checkpoint.

    Needs the qwen-asr package, which pins its own transformers version. Set
    window_sec for a checkpoint that stops after one sentence of a long clip.
    """
    import torch
    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.from_pretrained(repo, dtype=torch.float32,
                                          device_map=device)

    def transcribe(path):
        audio = load_audio(path)
        chunks = list(windows(audio, window_sec)) if window_sec else [audio]
        results = model.transcribe(
            audio=[(chunk, SAMPLE_RATE) for chunk in chunks])
        return " ".join(result.text for result in results)

    return transcribe


def make_seamless(repo, device):
    """Build a run(path) -> str closure over a SeamlessM4T v2 speech model."""
    import torch
    from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

    processor = AutoProcessor.from_pretrained(repo)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(repo) \
        .to(device).eval()

    def transcribe(path):
        texts = []
        for chunk in windows(load_audio(path), WHISPER_WINDOW_SEC):
            inputs = processor(audio=chunk, sampling_rate=SAMPLE_RATE,
                               return_tensors="pt").to(device)
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=440)
            texts.append(processor.decode(ids[0], skip_special_tokens=True))
        return " ".join(texts)

    return transcribe
