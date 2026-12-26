"""Count which clinical facts of a narrative survive its translation.

An LLM lists the facts of the English narrative once, then checks every
translation of that narrative against the list. This doesn't depend on
spelling or on the choice of words.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from translate import GPU_SHARE

LIST = """\
List the facts in this account of a death that matter for finding its cause: \
age and sex, each symptom, its order, duration and severity, symptoms said \
to be absent, care and treatment, and how and where the person died. Give \
one short statement per fact, and state absent symptoms as absent. Write \
each fact on its own line, with no numbering, headings or other text.

{english}"""
CHECK = """\
Below are facts from an account of a death and a machine translation of the \
same account. Judge only what the translation says, not what it may have \
meant.

For each fact, in order, answer "kept" if a doctor reading only the \
translation would learn it, "changed" if the translation says something that \
conflicts with it, and "lost" otherwise. Ignore whether the person is called \
he or she. Then list the symptoms, treatments and events the translation \
states that are not in the facts and are not a rewording of them.

Facts:
{facts}

Translation:
{translation}"""


def verdicts(count):
    return {"type": "object", "required": ["facts", "invented"],
            "additionalProperties": False, "properties": {
                "facts": {"type": "array", "minItems": count,
                          "maxItems": count, "items": {
                              "enum": ["kept", "changed", "lost"]}},
                "invented": {"type": "array", "maxItems": 15,
                             "items": {"type": "string",
                                       "maxLength": 150}}}}


def ask(llm, prompts, schemas=None):
    """Return the replies, parsed if there is a schema for each."""
    params = SamplingParams(temperature=0, max_tokens=1500)
    if schemas:
        params = [SamplingParams(temperature=0, max_tokens=1500,
                                 structured_outputs=StructuredOutputsParams(
                                     json=schema)) for schema in schemas]
    outputs = llm.chat([[{"role": "user", "content": p}] for p in prompts],
                       params, chat_template_kwargs={"enable_thinking": False})
    texts = [o.outputs[0].text for o in outputs]
    return [json.loads(t) for t in texts] if schemas else texts


def read_cases(path):
    """Return {(kind, language, case): (English narrative, translation)}."""
    parts = defaultdict(list)
    for row in map(json.loads, open(path)):
        if row["kind"].startswith("case"):
            case = row["id"].split("/")[0]
            parts[row["kind"], row["lang"], case, row["english"]].append(
                row["translation"])
    return {key: " ".join(texts) for key, texts in parts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("translations", nargs="+", type=Path)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--facts", type=Path, required=True,
                        help="Facts by narrative, listed if not there yet")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    items = [(path.stem, *key, text) for path in args.translations
             for key, text in read_cases(path).items()]
    llm = LLM(model=args.model, max_model_len=8192,
              gpu_memory_utilization=GPU_SHARE,
              structured_outputs_config={"backend": "xgrammar",
                                         "disable_any_whitespace": True})
    stories = sorted({item[4] for item in items})
    if not args.facts.exists():
        listed = [[line.strip(" -*") for line in text.split("\n")
                   if line.strip()] for text in ask(
                       llm, [LIST.format(english=s) for s in stories])]
        args.facts.write_text(json.dumps(dict(zip(stories, listed)),
                                         ensure_ascii=False, indent=1))
    facts = json.loads(args.facts.read_text())
    answers = ask(llm, [CHECK.format(
        facts="\n".join(f"{i}. {f}" for i, f in
                        enumerate(facts[item[4]], 1)),
        translation=item[5]) for item in items],
        [verdicts(len(facts[item[4]])) for item in items])
    totals, rows = defaultdict(lambda: [0, 0, 0, 0, 0]), []
    for (system, kind, lang, case, story, text), answer in zip(items,
                                                               answers):
        total = totals[system, kind, lang]
        for i, name in enumerate(("kept", "changed", "lost")):
            total[i] += answer["facts"].count(name)
        total[3] += len(answer["invented"])
        total[4] += 1
        rows.append({"system": system, "kind": kind, "lang": lang,
                     "case": case, "listed": facts[story], **answer})
    Path(args.output).write_text(
        json.dumps(rows, ensure_ascii=False, indent=1))
    for key, (kept, changed, lost, invented, cases) in sorted(
            totals.items()):
        count = kept + changed + lost
        print(*key, "kept %.0f%% changed %.0f%% invented %.1f a case" % (
            100 * kept / count, 100 * changed / count, invented / cases))
