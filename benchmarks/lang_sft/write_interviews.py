"""Write English verbal autopsy passages and translate them to train on.

Each passage is a piece of an invented interview. Its translation, paired
with the English, teaches a model the words relatives use for illness and
death. A translation is kept only if another model translates it back to
something close to the original.
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from itertools import groupby

from sacrebleu import sentence_chrf

from translate import GPU_SHARE, NAMES, NLLB

AGES = ["a newborn", "an infant", "a two-year-old", "a seven-year-old",
        "a teenager", "a 30-year-old", "a 45-year-old", "a 60-year-old",
        "a 75-year-old", "a 90-year-old"]
SPEAKERS = ["mother", "father", "grandmother", "daughter", "son", "wife",
            "husband", "sister", "uncle", "neighbor", "grandchild"]
TOPICS = ["how the illness started and how long it lasted",
          "fever, chills, headache or stiff neck",
          "cough, sputum, blood, chest pain or breathing",
          "diarrhea, vomiting, appetite, drinking or dehydration",
          "swelling of the legs, belly, face or whole body, and urine",
          "pain, weakness, weight loss, or being unable to walk or speak",
          "rash, wounds, itching, yellow eyes or pale skin",
          "fits, confusion, sleepiness or loss of consciousness",
          "visits to a traditional healer, herbs, bark, or cuts in the skin",
          "refusing or failing to reach the clinic, transport and money",
          "clinic visits, pills, injections, tests, HIV, TB or sugar",
          "pregnancy, labor, bleeding, or the baby at birth and feeding",
          "falls, burns, bites, drowning, traffic accidents or violence",
          "alcohol, tobacco, and illnesses the person had for years",
          "the last days, the last hours and where the person died",
          "symptoms the person did not have"]
FORMS = ["one relative telling it without interruption, in 3 to 6 sentences",
         "one or two very short answers",
         "an interviewer's question and the relative's answer",
         "the interviewer's introduction, thanks, or a single question",
         "a hesitant relative who corrects a date, a duration or a number"]
WRITE = """\
Write a piece of the transcript of an interview about how someone died, held \
in a village in {place}. It is about {age} who died of {cause}, and the \
relative speaking is the {speaker}. This piece covers {topic}. Form: {form}.

Use plain spoken English with everyday words, concrete details, and local \
habits. Say what did not happen as well as what did. Write only the words \
spoken, with no speaker labels, names, quotation marks or stage directions."""
TRANSLATE = ("Translate the following sentence from {source} to {target}."
             "\n\n{source}: {text}\n{target}:")
PLACES = {"ts": "Limpopo, South Africa", "zu": "KwaZulu-Natal, South Africa",
          "st": "the Free State, South Africa", "tw": "central Ghana"}


def chat(llm, prompts, **options):
    from vllm import SamplingParams
    outputs = llm.chat([[{"role": "user", "content": p}] for p in prompts],
                       SamplingParams(max_tokens=600, **options),
                       chat_template_kwargs={"enable_thinking": False})
    return [o.outputs[0].text.strip() for o in outputs]


def write(llm, count, causes):
    rng = random.Random(0)
    rows = [{"lang": lang, "kind": "interview", "id": f"{lang}-{i}"}
            for lang in NAMES for i in range(count)]
    prompts = [WRITE.format(
        place=PLACES[row["lang"]], age=rng.choice(AGES),
        cause=rng.choice(causes), speaker=rng.choice(SPEAKERS),
        topic=rng.choice(TOPICS), form=rng.choice(FORMS)) for row in rows]
    texts = chat(llm, prompts, temperature=1.0, top_p=0.95)
    return [{**row, "english": " ".join(text.split())}
            for row, text in zip(rows, texts)]


def run_nllb(name, texts, langs, reverse=False, batch=128, beams=4):
    """Translate English texts, or into English, sentence by sentence."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "mps"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        name, dtype=torch.float16).to(device).eval()
    sentences = [(lang, i, sentence) for i, (lang, text) in
                 enumerate(zip(langs, texts)) for sentence in
                 re.split(r"(?<=[.!?])\s+", text)]
    sentences.sort(key=lambda s: (s[0], len(s[2])))
    done = {}
    for lang, group in groupby(sentences, lambda s: s[0]):
        group = list(group)
        source, target = "eng_Latn", NLLB[lang]
        if reverse:
            source, target = target, source
        tokenizer.src_lang = source
        for at in range(0, len(group), batch):
            part = group[at:at + batch]
            inputs = tokenizer([s for *_, s in part], return_tensors="pt",
                               padding=True, truncation=True,
                               max_length=200).to(device)
            with torch.inference_mode():
                output = model.generate(
                    **inputs, num_beams=beams, max_new_tokens=200,
                    no_repeat_ngram_size=3, forced_bos_token_id=
                    tokenizer.convert_tokens_to_ids(target))
            done.update(zip(part, tokenizer.batch_decode(
                output, skip_special_tokens=True)))
            if at // batch % 50 == 0:
                print(lang, at, "of", len(group), flush=True)
    return [" ".join(done[lang, i, s]
                     for s in re.split(r"(?<=[.!?])\s+", text))
            for i, (lang, text) in enumerate(zip(langs, texts))]


def get_words(text):
    return re.findall(r"[^\W\d_]+", text.lower())


def get_vocabularies(transcripts):
    """Return the words seen a few times in the speech of each language."""
    counts = defaultdict(Counter)
    for row in map(json.loads, open(transcripts)):
        counts[row["lang"]].update(get_words(row["source"]))
    return {lang: {word for word, n in seen.items() if n > 2}
            for lang, seen in counts.items()}


def in_language(row, vocabularies):
    """Return whether a passage is in the language it should be in.

    Models slip into related languages, such as Setswana for Tsonga, and
    translate them back correctly, so the agreement does not show it.
    """
    words = get_words(row["source"])
    known = {lang: sum(word in seen for word in words) / max(len(words), 1)
             for lang, seen in vocabularies.items()}
    own = known.pop(row["lang"])
    return own > 0.5 and own - max(known.values()) > 0.15


def bare(text):
    """Return a translation without the remarks the model puts around it."""
    names = "|".join(["English", "Translation", *NAMES.values()])
    header = rf"\*\*[^*\n]*(?:{names})[^*\n]*\*\*:?|Here is .*?:\s*\n"
    text = re.split(header, text)[-1].strip().lstrip("*-\n ")
    text = re.split(r"\n\s*(?:\*{3}|\*\s|-{3}|#{3})|\(?\bNote\b|"
                    r"\W*(?:Key |For a more|Wait, let me)", text)[0]
    # Words are explained in brackets
    text = re.sub(r"\([^)]*\)", "", text)
    return " ".join(re.sub(r"[*\"“”]", " ", text).split())


def usable(row, vocabularies):
    """Return whether a passage is complete, in one language only."""
    ratio = len(row["source"].split()) / len(row["english"].split())
    return 0.5 < ratio < 2 and in_language(row, vocabularies) and \
        not re.search(r"\b(?:the|this|translation)\b", row["source"], re.I)


def pick(paths, transcripts):
    """Return the row with the best agreement for each passage."""
    vocabularies = get_vocabularies(transcripts)
    best = {}
    for row in (json.loads(line) for path in paths for line in open(path)):
        row["source"] = bare(row["source"])
        if usable(row, vocabularies) and (
                row["id"] not in best or
                row["agreement"] > best[row["id"]]["agreement"]):
            best[row["id"]] = row
    return list(best.values())


def translate(llm, rows):
    texts = chat(llm, [TRANSLATE.format(
        source="English", target=NAMES[r["lang"]], text=r["english"])
        for r in rows], temperature=0)
    return [{**row, "source": text} for row, text in zip(rows, texts)]


def translate_back(llm, rows):
    return map(bare, chat(llm, [TRANSLATE.format(
        source=NAMES[r["lang"]], target="English", text=r["source"])
        for r in rows], temperature=0))


def add_agreement(rows, texts):
    """Add how close each translation comes to the English when reversed."""
    return [{**row, "back": text, "agreement":
             sentence_chrf(text, [row["english"]]).score}
            for row, text in zip(rows, texts)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["write", "translate", "check",
                                         "pick"])
    parser.add_argument("--model")
    parser.add_argument("--input", nargs="+",
                        help="Output of the previous step, several to pick")
    parser.add_argument("--langs", nargs="+", choices=NAMES,
                        default=list(NAMES))
    parser.add_argument("--transcripts",
                        help="Transcribed speech, to recognize languages")
    parser.add_argument("--causes", help="WHO VA cause list for writing")
    parser.add_argument("--count", type=int, default=12000,
                        help="Passages per language")
    parser.add_argument("--vllm-args", type=json.loads, default={})
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.step == "write":
        rows = []
    elif args.step == "pick":
        rows = pick(args.input, args.transcripts)
    else:
        rows = [json.loads(line) for line in open(args.input[0])]
        rows = [r for r in rows if r["lang"] in args.langs]
    langs = [r["lang"] for r in rows]
    if args.step == "translate" and "nllb" in args.model:
        texts = run_nllb(args.model, [r["english"] for r in rows], langs)
        rows = [{**row, "source": t} for row, t in zip(rows, texts)]
    elif args.step == "check" and "nllb" in args.model:
        rows = add_agreement(rows, run_nllb(
            args.model, [r["source"] for r in rows], langs, reverse=True,
            batch=48, beams=1))
    elif args.step != "pick":
        from vllm import LLM
        llm = LLM(model=args.model, max_model_len=4096,
                  gpu_memory_utilization=GPU_SHARE, **args.vllm_args)
        if args.step == "write":
            with open(args.causes) as file:
                # Rows without codes are group headings
                causes = [row["who_va_name"] for row in csv.DictReader(file)
                          if row["icd10_codes"]]
            rows = write(llm, args.count, causes)
        else:
            rows = translate(llm, rows) if args.step == "translate" else \
                add_agreement(rows, translate_back(llm, rows))
    with open(args.output, "w") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
