"""Download the models one site profile needs, so CODA can then run offline.

Pulls the profile's Ollama models that are missing and loads its speech model
once, which caches it, along with its translation model for a non-English
profile and the WHO VA questionnaire when the profile selects questions with
it, for which the fine-tuned answer model is optional. With the argument
``ollama``, only pulls the Ollama models. A ``HF_TOKEN`` in the environment is
saved for later starts.
"""
import os
import subprocess
import sys

from coda.config import settings


def ollama_models():
    """Return the Ollama models the profile uses."""
    models = set()
    if settings.inference.llm.provider == "ollama":
        models.add(settings.inference.llm.model)
    if settings.app.show_clinical_note and settings.app.ocr_model:
        models.add(settings.app.ocr_model)
    return models


def pull(model, check=True):
    """Download an Ollama model if missing and return whether it is there."""
    if not subprocess.run(["ollama", "show", model],
                          capture_output=True).returncode:
        return True
    print(f"Downloading {model}...", flush=True)
    return not subprocess.run(["ollama", "pull", model],
                              check=check).returncode


def main():
    for model in sorted(ollama_models()):
        pull(model)
    selection = settings.inference.get("question_selection", "llm")
    answer_model = settings.inference.get("question_answer_model")
    if selection != "llm" and answer_model \
            and not pull(answer_model, check=False):
        print(f"{answer_model} could not be downloaded, so the inference "
              f"model codes the questionnaire answers", flush=True)
    if sys.argv[1:] == ["ollama"]:
        return
    if os.getenv("HF_TOKEN"):
        from huggingface_hub import login
        login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
    profile = " ".join(filter(None, [settings.site, settings.usecase]))
    print(f"Preparing the {profile} speech models...", flush=True)
    from coda.dialogue import create_transcriber
    from coda.dialogue import language_transcriber
    dialogue = settings.dialogue
    transcribers = [(dialogue.transcriber_backend,
                     dialogue.transcriber_model or None)]
    transcribers += [language_transcriber(language)
                     for language in dialogue.language_transcribers]
    for backend, model in dict.fromkeys(transcribers):
        create_transcriber(backend, model=model)
    from coda.translate import create_translator, text_backend
    backend = text_backend(settings.translate.backend,
                           dialogue.transcriber_backend)
    languages = {dialogue.language, *dialogue.language_transcribers}
    if languages != {"en"} and backend:
        print(f"Preparing the {profile} translation model...", flush=True)
        same = backend == settings.translate.backend
        create_translator(
            backend, model=same and settings.translate.model or None).load()
    if selection != "llm":
        from coda.inference.champs_prompted.who_questions import \
            WhoQuestions
        try:
            questions = WhoQuestions(
                selection, None, skip_logic=settings.inference.get(
                    "question_skip_logic", True))
        except ImportError:
            print(f"The {profile} questionnaire needs codalg, which is not "
                  f"installed, so the LLM writes its questions", flush=True)
            return
        print(f"Preparing the {profile} questionnaire...", flush=True)
        questions.start()


if __name__ == "__main__":
    main()
