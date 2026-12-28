"""Download the models one site profile needs, so CODA can then run offline.

Pulls the profile's Ollama models that are missing and loads its speech model
once, which caches it, along with its translation model for a non-English
profile and the WHO VA questionnaire when the profile selects questions with
it, for which the fine-tuned answer model is optional. With the argument
``ollama``, only pulls the Ollama models, and with ``token``, only prints the
restricted models if the Hugging Face token can't read them all. A
``HF_TOKEN`` in the environment is saved for later starts.
"""
import os
import subprocess
import sys
import tempfile

from coda.config import settings


def ollama_models():
    """Return the Ollama models the profile uses."""
    models = set()
    if settings.inference.llm.provider == "ollama":
        models.add(settings.inference.llm.model)
    if settings.app.show_clinical_note and settings.app.ocr_model:
        models.add(settings.app.ocr_model)
    return models


def installed(model):
    """Return whether Ollama has the model."""
    return not subprocess.run(["ollama", "show", model],
                              capture_output=True).returncode


def install_answer_model(model):
    """Add the answer model to Ollama from its Hugging Face repository.

    The file is named after the model's tag. The repository is private, so
    this needs a saved token or ``HF_TOKEN``.
    """
    from huggingface_hub import hf_hub_download
    name, tag = model.split(":")
    path = hf_hub_download(f"gyorilab/{name}", f"{tag}.gguf")
    with tempfile.NamedTemporaryFile("w") as modelfile:
        modelfile.write(f'FROM "{path}"\nTEMPLATE {{{{ .Prompt }}}}\n'
                        f'PARAMETER temperature 0\n')
        modelfile.flush()
        subprocess.run(["ollama", "create", model, "-f", modelfile.name],
                       check=True)


def token_works():
    """Return whether the token can read the profile's restricted models."""
    from huggingface_hub import auth_check
    from huggingface_hub.errors import HfHubHTTPError
    for model in settings.restricted_models:
        try:
            auth_check(model)
        except HfHubHTTPError as e:
            if e.response.status_code in (401, 403, 404):
                return False
        except OSError:
            # Offline, so access is unknown
            pass
        except ValueError:
            # Characters that can't be in a token
            return False
    return True


def main():
    if sys.argv[1:] == ["token"]:
        if not token_works():
            print("\n".join(settings.restricted_models))
        return
    for model in sorted(ollama_models()):
        if not installed(model):
            print(f"Downloading {model}...", flush=True)
            subprocess.run(["ollama", "pull", model], check=True)
    if sys.argv[1:] == ["ollama"]:
        return
    if os.getenv("HF_TOKEN"):
        from huggingface_hub import login
        login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
    selection = settings.inference.get("question_selection", "llm")
    answer_model = settings.inference.get("question_answer_model")
    if selection != "llm" and answer_model and not installed(answer_model):
        print(f"Downloading {answer_model}...", flush=True)
        try:
            install_answer_model(answer_model)
        except (OSError, ValueError, subprocess.CalledProcessError) as e:
            print(f"{answer_model} could not be installed, so the inference "
                  f"model codes the questionnaire answers. Run the "
                  f"installation again to retry: {e}", flush=True)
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
