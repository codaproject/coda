"""Translate a test set with one model on a GPU.

NLLB models run in transformers, all others in vLLM.
"""
import argparse
import json
import os
from pathlib import Path

# Lower it to share a GPU with another process
GPU_SHARE = float(os.environ.get("GPU_SHARE", 0.9))

NAMES = {"ts": "Tsonga", "zu": "Zulu", "st": "Southern Sotho", "tw": "Twi"}
NLLB = {"ts": "tso_Latn", "zu": "zul_Latn", "st": "sot_Latn",
        "tw": "twi_Latn"}
PLAIN = ("Translate the following sentence from {name} to English.\n\n"
         "{name}: {text}\nEnglish:")
INTERVIEW = """\
Translate this {name} text to English. It is an automatic transcript of a \
verbal autopsy interview, in which a relative describes an illness and death. \
It has no punctuation, some words are misrecognized, and English words are \
mixed in. Translate only what is there, in plain English with punctuation. \
Where a part makes no sense, write [unclear] instead of guessing. Return only \
the translation.

{text}"""
TRANSLATEGEMMA = """\
<bos><start_of_turn>user
You are a professional {name} ({lang}) to English (en) translator. Your goal \
is to accurately convey the meaning and nuances of the original {name} text \
while adhering to English grammar, vocabulary, and cultural sensitivities.
Produce only the English translation, without any additional explanations or \
commentary. Please translate the following {name} text into English:


{text}<end_of_turn>
<start_of_turn>model
"""


def run_nllb(model_name, rows):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name, dtype=torch.float16).cuda().eval()
    replies = [None] * len(rows)
    for lang, code in NLLB.items():
        tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang=code)
        order = sorted((i for i, r in enumerate(rows) if r["lang"] == lang),
                       key=lambda i: len(rows[i]["source"]))
        for start in range(0, len(order), 32):
            batch = order[start:start + 32]
            inputs = tokenizer([rows[i]["source"] for i in batch],
                               return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                output = model.generate(
                    **inputs, num_beams=4, max_new_tokens=400,
                    no_repeat_ngram_size=3, forced_bos_token_id=
                    tokenizer.convert_tokens_to_ids("eng_Latn"))
            texts = tokenizer.batch_decode(output, skip_special_tokens=True)
            for i, text in zip(batch, texts):
                replies[i] = text
    return replies


def run_vllm(model_name, rows, template, extra):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_name, max_model_len=4096,
              gpu_memory_utilization=GPU_SHARE, **extra)
    sampling = SamplingParams(temperature=0, max_tokens=900)
    prompts = [template.format(name=NAMES[r["lang"]], lang=r["lang"],
                               text=r["source"]) for r in rows]
    if template is TRANSLATEGEMMA:
        prompts = [{"prompt_token_ids": llm.get_tokenizer().encode(
            p, add_special_tokens=False)} for p in prompts]
        outputs = llm.generate(prompts, sampling)
    else:
        outputs = llm.chat([[{"role": "user", "content": p}]
                            for p in prompts], sampling,
                           chat_template_kwargs={"enable_thinking": False})
    return [o.outputs[0].text.strip() for o in outputs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="plain",
                        choices=["plain", "interview"])
    parser.add_argument("--vllm-args", type=json.loads, default={})
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.input)]
    if "nllb" in args.model:
        replies = run_nllb(args.model, rows)
    else:
        template = {"plain": PLAIN, "interview": INTERVIEW}[args.prompt]
        if "translategemma" in args.model:
            template = TRANSLATEGEMMA
        replies = run_vllm(args.model, rows, template, args.vllm_args)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as out:
        for row, reply in zip(rows, replies):
            out.write(json.dumps({**row, "translation": reply},
                                 ensure_ascii=False) + "\n")
