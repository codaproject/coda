"""Code form answers with a fine-tuned model.

The prompt has every question, then the transcript as numbered sentences,
then the number of the first new sentence. The reply has a line per answer
that the new sentences give: question code, answer, supporting sentences,
for example "147 no 12-13". Only the end of the prompt changes as an
interview goes on, so an LLM server can cache the rest.
"""
import logging
import re

from coda.llm_api import create_llm_client

logger = logging.getLogger(__name__)

# Context window in tokens, for transcripts of up to about 8,000 words
NUM_CTX = 16384
# Choices that give no answer
NON_ANSWERS = {"dk", "ref"}
SYSTEM_PROMPT = """\
You code verbal autopsy interviews. Find the answers the transcript gives \
to the questions, counting only answers supported by sentence FROM or later.
Write one line per answer: question code, answer, supporting sentence \
numbers, for example "147 no 12-13".
Answer yes or no unless the question lists other choices or asks for a \
number. Answer no_answer if the question was asked and the reply does not \
answer it. Leave out questions the transcript does not address. Write none \
if there are no answers."""
SENTENCE_END = re.compile(r"(?<=[.?!])\s+|\n+")
LINE = re.compile(r"(\S+) (.+?) (\d+)(?:-(\d+))?")


def create_answer_client(model):
    """Return a client of an Ollama model, or None if it is not available."""
    try:
        client = create_llm_client(provider="ollama", model=model)
        client.client.show(model)
    except Exception as e:
        logger.warning("Answer model %s is not available, the LLM codes the "
                       "form answers instead: %s", model, e)
        return None
    client.num_ctx = NUM_CTX
    client.think = False
    return client


def code(question):
    """Return the short code of a form question."""
    return re.sub(r"^id10", "", question, flags=re.IGNORECASE)


def sentences(text):
    """Return the sentences of a transcript."""
    return [s.strip() for s in SENTENCE_END.split(text) if s.strip()]


def question_line(question, field):
    """Return a question's line in the prompt, with choices beyond yes/no."""
    choices = field["choices"]
    if isinstance(choices, list):
        names = [c for c in choices if c.lower() not in NON_ANSWERS]
        hint = "" if set(names) == {"yes", "no"} else \
            f" [{' | '.join(names)}]"
        if field["type"] == "select all that apply":
            hint += " [any of]"
    else:
        hint = " [number]"
    return f"{code(question)}: {field['label']}{hint}"


def user_prompt(fields, numbered, start=1):
    """Return the prompt for coding answers, starting at a sentence."""
    questions = "\n".join(question_line(q, f) for q, f in fields.iterrows())
    transcript = "\n".join(f"{i} {s}" for i, s in enumerate(numbered, 1))
    return f"## QUESTIONS\n{questions}\n\n## TRANSCRIPT\n{transcript}\n\n" \
           f"## FROM {start}"


def first_new_sentence(before, now):
    """Return the number of the first sentence that differs from before."""
    same = 0
    while same < min(len(before), len(now)) and before[same] == now[same]:
        same += 1
    return same + 1


def parse_reply(reply, fields, numbered):
    """Return the answer and evidence of each question in a reply."""
    questions = {code(q): q for q in fields.index}
    found = {}
    for line in reply.splitlines():
        match = LINE.fullmatch(line.strip())
        if not match or match[1] not in questions:
            continue
        first, last = int(match[3]), int(match[4] or match[3])
        if 1 <= first <= last <= len(numbered):
            found[questions[match[1]]] = {
                "answer": match[2],
                "evidence": " ".join(numbered[first - 1:last])}
    return found
