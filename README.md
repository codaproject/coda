CODA: Cause of Death Determination Assistant
============================================

This repository implements the Cause of Death Determination Assistant (CODA)
application which automates cause of death determination via an AI-assisted
interview process.

Installation
------------

Install directly from GitHub

```bash
pip install git+https://github.com/codaproject/coda.git
```

Or clone and install locally

```bash
git clone https://github.com/codaproject/coda.git
cd coda
pip install -e .
```

The knowledge graph data under `kg/` is stored with Git LFS. Before building
the KG image, install [Git LFS](https://git-lfs.com/) for your platform and run:

```bash
git lfs install
git lfs pull
```

Without the LFS objects, the `*.tsv.gz` files are small text pointers and the
Neo4j import step will fail. Git LFS is not required when installing only the
Python package or when using the pre-built Docker images.

Modules
-------

- `coda.app`: Browser-based web application.
- `coda.dialogue`: Dialogue processing including transcription and
  management of grounding to ontologies.
- `coda.grounding`: Models for grounding transcribed dialogue to
  medical terminologies and ontologies.
- `coda.inference`: Base classes and wrappers for cause of death
  inference engines.
- `coda.kg`: Code to build and interact with the CODA Knowledge Graph
  which draws on multiple fragmented sources to assemble terminologies,
  ontologies, prior knowledge and data.
- `coda.resources`: Version controlled, pre-processed or curated
  resource files.

CODA Knowledge Graph
--------------------
The CODA Knowledge Graph integrates multiple data sources to create a comprehensive
medical knowledge base. The following table summarizes the content and structure
contributed by each source:

| Source | Node Types | Edge Types | Semantics                                                                                                                                                                                        |
|--------|-----------|------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **ICD-10** | `icd10`: Disease classification codes | `is_a` (hierarchical) | WHO International Classification of Diseases, 10th revision. Provides standardized disease codes with hierarchical relationships.                                                                |
| **ICD-11** | `icd11`: Disease classification codes | `is_a` (hierarchy)<br>`maps_to` (ICD-11 to ICD-10) | WHO ICD-11 revision with mappings to ICD-10. Enables cross-version code translation.                                                                                                             |
| **ACME** | `icd10`: ICD-10 codes and code ranges | `causes` (causal relationships from Table D)<br>`part_of_range` (code to range membership) | CDC's WHO ICD-10 ACME decision tables encoding causal relationships between diseases for underlying cause of death determination. Sourced from [openacme](https://github.com/gyorilab/openacme). |
| **PHMRC** | `phmrc`: Verbal autopsy terms | `maps_to` (ICD-10 to PHMRC) | Population Health Metrics Research Consortium terms used in VA data collection, mapped to ICD-10 codes.                                                                                          |
| **WHO VA** | `who.va`: VA cause categories | `is_a` (hierarchy)<br>`maps_to` (ICD-10 to WHO VA) | WHO Verbal Autopsy cause categories with hierarchical structure and ICD-10 code range mappings.                                                                                                  |
| **ProbBase** | `who.va.q`: VA interview questions | `probbase_rel` (questions to causes) | InterVA probability base linking VA interview questions to WHO VA causes with probability values.                                                                                                |
| **HPO** | `hp`: Phenotypes<br>`omim`, `orpha`, `decipher`: Diseases | `has_phenotype` (disease to phenotype) | Human Phenotype Ontology annotations linking diseases to clinical phenotypes with evidence, frequency, and onset metadata.                                                                       |
| **MeSH** | `mesh`: Diseases, pathogens, geographic locations | `isa` (hierarchical) | Medical Subject Headings hierarchy filtered to diseases, pathogens, and geographic locations.                                                                                                    |
| **MONDO** | `mondo`: Diseases | `skos:exactMatch` (MONDO to icd10/icd11/mesh/omim/orpha) | Mondo Disease Ontology providing cross-references that bridge MONDO disease terms to ICD-10, ICD-11, MeSH, OMIM, and Orphanet identifiers used across the KG.                                     |
| **WDI** | `wdi`: Development/health indicators | `has_indicator` (country to indicator) | World Bank World Development Indicators and World Health Indicators linked to country nodes, with time-series data stored as year-value mappings on edges.                                       |
| **WHO Mortality** | `who_mortality`: Country nodes with population data | `has_mortality` (country to ICD-10 cause) | WHO Mortality Database providing national death counts by ICD-10 cause from 2021 onwards, broken down by year, sex, and age group. Country nodes carry population and birth data.                |

Running CODA on a Mac
---------------------

To install CODA on an Apple Silicon Mac as double-clickable apps that start
CODA and update it to new releases, see [mac/README.md](mac/README.md).

Running CODA using Docker
-------------------------

CODA supports two primary run paths:

- local source startup via `./startup.sh`
- containerized deployment via `docker compose up`

For remote hosts and shared environments, prefer the Docker Compose path.

The default containerized deployment includes all three services:

- **kg** (`coda.kg`) - Neo4j knowledge graph
- **inference** (`coda.inference`) - inference API
- **app** (`coda.app`) - web application

### Running without cloning the repository

If you have Docker installed, you can run CODA without cloning the repository.
Download the Compose file and example environment file, then configure your
settings:

```bash
curl -O https://raw.githubusercontent.com/codaproject/coda/main/docker-compose.yml
curl -O https://raw.githubusercontent.com/codaproject/coda/main/.env.example
cp .env.example .env
# Edit .env for either OpenAI or Ollama
docker compose pull
docker compose up --no-build
```

This pulls the pre-built images from Docker Hub and starts the full stack
without requiring the repository's Dockerfiles or build context.

### Running with Docker Compose from source

Source builds include the KG image and therefore require the Git LFS data:

```bash
git lfs install
git lfs pull
cp .env.example .env
# Edit .env for either OpenAI or Ollama
docker compose up --build
```

You can verify the KG files were downloaded before building:

```bash
file kg/*.tsv.gz
```

The files should be reported as gzip-compressed data, not ASCII text.

Both Compose paths publish these endpoints by default:

- CODA web UI at `http://localhost:8000` (`https` with TLS enabled)
- phone or tablet TLS certificate setup at `http://<laptop-ip>:8001` (with TLS
  enabled)
- CODA app health check at `http://localhost:8000/health` (`https` with TLS
  enabled)
- inference API documentation at `http://localhost:5123/docs`
- inference health check at `http://localhost:5123/health`
- Neo4j browser at `http://localhost:7474`
- Neo4j Bolt at `bolt://localhost:7687`

If you change `CODA_APP__PORT`, `CODA_APP__SETUP_PORT`, `CODA_INFERENCE__PORT`,
`NEO4J_HTTP_PORT`, or `NEO4J_BOLT_PORT`, replace the corresponding port in
these URLs.

All configuration lives in `config/settings.yaml` (one namespace per module).
Any value can be overridden with a `CODA_`-prefixed environment variable, using
`__` (double underscore) to descend into nested keys — e.g. `CODA_APP__PORT`
overrides `app.port`, and `CODA_GROUNDER__RAG__RETRIEVER__ONTOLOGY` overrides
`grounder.rag.retriever.ontology`. For ICD-11 grounding, edit the
`grounder.rag` section of `config/settings.yaml` (the comments there show which
values to change) or set the corresponding `CODA_`-prefixed vars.
`OPENAI_API_KEY` and `SPEECHMATICS_API_KEY` keep their conventional
(non-`CODA`-prefixed) names.

The Compose path is env-driven. The main runtime variables are:

- `CODA_APP__HOST`, `CODA_APP__PORT`
- `CODA_APP__TLS`, `CODA_APP__TLS_DIR`, `CODA_APP__SETUP_PORT` for phone/tablet
  HTTPS. Compose turns TLS on and keeps the certificate authority in `./certs`
- `CODA_INFERENCE__HOST`, `CODA_INFERENCE__PORT`
- `CODA_INFERENCE__LLM__PROVIDER`, `CODA_INFERENCE__LLM__MODEL`
- `OPENAI_API_KEY`
- `CODA_LLM__OLLAMA__BASE_URL` when using Ollama
- `CODA_GROUNDER__RAG__LLM__PROVIDER`, `CODA_GROUNDER__RAG__LLM__MODEL`,
  `CODA_GROUNDER__RAG__RETRIEVER__ONTOLOGY`,
  `CODA_GROUNDER__RAG__RERANKER__ENABLED`
- `CODA_DIALOGUE__TRANSCRIBER_BACKEND` selects the **app/server** speech-to-text
  backend (default `whisper-livekit`, a low-latency in-process streaming
  backend; alternatives `faster-whisper`, `whisper`, `speechmatics`, `openai`,
  `indic-conformer`, `mms`). Transcription uses the `small` model by default, and the
  app image pre-downloads the faster-whisper `small` model, which
  `whisper-livekit` reuses. The `coda` CLI is batch-oriented and defaults to
  `faster-whisper` instead (faster and more accurate for whole files); override
  with `--transcriber`.
- `CODA_DIALOGUE__TRANSCRIBER_MODEL` picks the model the backend loads, unset
  means the backend's own default. Its meaning is backend-specific: a Whisper
  size, a Speechmatics operating point, an OpenAI model (`gpt-transcribe` or
  `gpt-live-transcribe`), an IndicConformer decoding strategy (`ctc` or `rnnt`),
  or an MMS model (`facebook/mms-1b-all`)
- `CODA_DIALOGUE__LANGUAGE` is the spoken language of the interview and
  `CODA_APP__UI_LANGUAGE` is the language the interface starts in (a browser
  that has already chosen one in Settings keeps its own choice)
- `CODA_TRANSLATE__BACKEND` is how non-English speech reaches the inference
  agent in English: `madlad` (the default) translates the transcript locally
  with MADLAD-400, and `whisper_translate` uses Whisper's direct
  speech-to-English task on the `whisper` backend. `CODA_TRANSLATE__MODEL`
  picks the backend's model
- `CODA_KG__URL` when Neo4j is outside the standard deployment topology
- `CODA_APP__ONBOARDING_NOTICE__FILE` points at a deployment-specific HTML
  fragment shown on the onboarding page before the consent checkbox (unset
  means no notice); `CODA_APP__ONBOARDING_NOTICE__VERSION` is the consent
  version, bumped to make browsers that already consented see it again
- `CODA_STORAGE__ENABLED` turns on per-case storage (off by default; nothing
  is written to disk while it is off). Each case, a session up to the next
  Reset, gets its own folder under `CODA_STORAGE__OUTPUT_DIR` (default
  `~/.data/coda/cases`) with a `manifest.json` (settings and model versions),
  transcripts in the spoken language and English, per-chunk grounding
  annotations (`chunks.jsonl`), every inference result with the follow-up
  questions shown and when (`inference.jsonl`), and timings (`timing.jsonl`).
  `CODA_STORAGE__STORE__AUDIO=true` also keeps the raw audio as `audio.wav`.
  A case is inferred either from a voice recording or from clinical notes,
  never both. A case made from notes is stored too, keeping the notes'
  filenames and text, or only their filenames with
  `CODA_STORAGE__STORE__NOTES=false`. An audio file added as a note keeps
  its transcript and, if not in English, its translation.
  Each item can be switched off under `storage.store` in `settings.yaml`.
  [CASE_STORAGE.md](CASE_STORAGE.md) lists every file and its schema.
- `CODA_STORAGE__BROWSE=true` lists the stored cases in History, where they
  open with their recording when audio was kept, and can be continued. Anyone
  who can reach the server can then read every case, so enable it only where
  access is restricted. Separately, each browser can save its own sessions
  (transcript and results, no audio or note text) with "Save sessions on this
  device" in Settings. History shows both, and marks each row as kept on the
  server, on this device, or both, and as inferred from a voice recording or a
  clinical note. Settings shows which of these are on.
- `CODA_LOGGING__LEVEL` and `CODA_LOGGING__FILE` set the application log level
  and an optional log file (logs always go to stderr as well)
- `NEO4J_HTTP_PORT`, `NEO4J_BOLT_PORT`

`CODA_INFERENCE__URL` is wired automatically for Compose and normally does not
need to be set there. `CODA_DIALOGUE__DEVICE` and the `COMPUTE_DEVICE` image
build argument are documented in `.env.example` for GPU deployments.

> **Migration note:** configuration was unified into `config/settings.yaml` +
> Dynaconf. The old flat environment variables were renamed to the `CODA_`
> nested scheme: `APP_PORT` → `CODA_APP__PORT`, `INFERENCE_LLM_MODEL` →
> `CODA_INFERENCE__LLM__MODEL`, `RAG_ONTOLOGY` →
> `CODA_GROUNDER__RAG__RETRIEVER__ONTOLOGY`, `RAG_USE_RERANKER` →
> `CODA_GROUNDER__RAG__RERANKER__ENABLED`, `CODA_KG_URL` → `CODA_KG__URL`,
> `TRANSCRIBER_BACKEND` → `CODA_DIALOGUE__TRANSCRIBER_BACKEND`,
> `CODA_DEVICE` → `CODA_DIALOGUE__DEVICE`,
> `CODA_ONBOARDING_NOTICE_FILE` → `CODA_APP__ONBOARDING_NOTICE__FILE`,
> `CODA_ONBOARDING_NOTICE_VERSION` → `CODA_APP__ONBOARDING_NOTICE__VERSION`, and
> so on. `OPENAI_API_KEY` and `SPEECHMATICS_API_KEY` are unchanged. The old
> names are no longer read; update existing `.env` files accordingly.

On Apple Silicon, the `whisper-livekit` backend can run on the GPU via Apple's
MLX. Install `mlx-whisper` and set the backend to use it:

```bash
pip install mlx-whisper
CODA_DIALOGUE__WHISPER_LIVEKIT__BACKEND=mlx-whisper ./startup.sh
```

Minimal `.env` examples:

OpenAI-backed inference:

```bash
OPENAI_API_KEY=your-openai-api-key-here
CODA_INFERENCE__LLM__PROVIDER=openai
CODA_INFERENCE__LLM__MODEL=gpt-5.4-mini
```

Ollama-backed inference:

```bash
CODA_INFERENCE__LLM__PROVIDER=ollama
CODA_INFERENCE__LLM__MODEL=llama3.2
```

Custom local LLM backend on a Mac: the `openai` provider can point at any
OpenAI-compatible server via `OPENAI_BASE_URL`. For example, run an Apple
Silicon MLX model locally with `mlx-openai-server`, which enforces the JSON
schema CODA needs (LM Studio works too):

```bash
pip install mlx-openai-server
mlx-openai-server launch --model-path mlx-community/Qwen2.5-7B-Instruct-4bit --model-type lm --port 8080
```

```bash
CODA_INFERENCE__LLM__PROVIDER=openai
CODA_INFERENCE__LLM__MODEL=mlx-community/Qwen2.5-7B-Instruct-4bit
OPENAI_BASE_URL=http://localhost:8080/v1
```

Bangla with AI4Bharat's IndicConformer, whose dependencies are an extra
(`pip install "coda[indic-conformer]"`):

```bash
CODA_DIALOGUE__TRANSCRIBER_BACKEND=indic-conformer
CODA_DIALOGUE__TRANSCRIBER_MODEL=ctc
CODA_DIALOGUE__LANGUAGE=bn
CODA_APP__UI_LANGUAGE=bn
```

Twi with the fine-tuned Whisper and NLLB models. For Xitsonga (`ts`), isiZulu
(`zu`) or Sesotho (`st`), use `coda-tso-turbo`, `coda-zul-turbo` or
`coda-sot-turbo`:

```bash
CODA_DIALOGUE__TRANSCRIBER_BACKEND=whisper-livekit
CODA_DIALOGUE__TRANSCRIBER_MODEL=coda-twi-turbo
CODA_DIALOGUE__LANGUAGE=tw
CODA_TRANSLATE__BACKEND=ctranslate2
CODA_TRANSLATE__MODEL=coda-nllb-1.3b
```

Meta's MMS (`facebook/mms-1b-all`) covers languages that Whisper does not. As a
`whisper-livekit` model it streams, and the `mms` backend instead transcribes
3-second chunks.

Transcripts stay in the spoken language and are translated to English before
inference.

Follow-up questions from the WHO VA 2016 form, ranked by information gain
for the child agent with ICD-11 coding (`pip install "coda[questions]"`):

```bash
CODA_INFERENCE__CHAMPS_PROMPTED__CODING=icd11
CODA_INFERENCE__QUESTION_SELECTION=voi
```

The form answers in the transcript are coded with a fine-tuned Qwen3-1.7B
model in Ollama, or by prompting the inference LLM if that model is not
installed. To always prompt the inference LLM:

```bash
CODA_INFERENCE__QUESTION_ANSWER_MODEL=
```

The RAG grounder has its own provider and model settings. They default to
OpenAI with `gpt-4o-mini` and are used only when RAG is selected in the app:

```bash
CODA_GROUNDER__RAG__LLM__PROVIDER=openai
CODA_GROUNDER__RAG__LLM__MODEL=gpt-4o-mini
CODA_GROUNDER__RAG__RETRIEVER__ONTOLOGY=icd10
CODA_GROUNDER__RAG__RERANKER__ENABLED=true
```

For local source startup, Ollama defaults to `http://localhost:11434`.

For Docker Compose, CODA defaults to
`http://host.docker.internal:11434`, because `localhost` inside a container
refers to the container itself. On Linux, Ollama must also listen on an address
reachable from Docker rather than only on `127.0.0.1`. For example:

```bash
OLLAMA_HOST=0.0.0.0:11434 ollama serve
```

For a systemd-managed Ollama installation, add the environment variable to the
service and restart it:

```bash
sudo systemctl edit ollama
```

Add:

```ini
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
```

When using `systemctl edit`, place those lines in the override section below
the generated comments. Lines left in the commented instruction area are not
saved, and systemd will report that the new contents are empty.

Then apply the change:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

Verify that Ollama is no longer bound only to `127.0.0.1`:

```bash
ss -ltnp | grep ':11434'
```

Only expose that port on a trusted host/network. You can override the endpoint
for either deployment path with `CODA_LLM__OLLAMA__BASE_URL`.

Before starting CODA, confirm the configured model is available:

```bash
ollama pull llama3.2
ollama list
```

### Building and running the knowledge graph only

To build and run just the CODA knowledge graph, first download its Git LFS
assets:

```bash
git lfs install
git lfs pull
docker build --tag coda.kg:latest -f Dockerfile.kg .
docker run -it -p 7687:7687 -p 7474:7474 coda.kg:latest
```

Running CODA locally with Python
---------------------------------

From a cloned checkout with the package installed, copy `.env.example` to
`.env`, update the values you need, and start the local stack:

```bash
cp .env.example .env
# Edit .env for either OpenAI or Ollama
./startup.sh
```

`startup.sh` uses the same runtime env contract as Docker Compose and launches
the inference service and web app together. With the default ports, open the
web UI at `https://localhost:8000` (`http` if TLS is disabled). If on https,
there may be a certificate warning that the laptop browser can continue past.
The inference health endpoint is `http://localhost:5123/health`. The script also
prints a phone setup address on port 8001 when TLS is enabled.

Alternatively, you can start the services individually. Start the inference
agent after exporting the values from `.env`:

```bash
set -a
source .env
set +a
python -m coda.inference.agent
```

The Python modules read environment variables, but do not load `.env`
themselves. The commands above export the file before starting the service.
The inference service uses:

- `CODA_INFERENCE__HOST` / `CODA_INFERENCE__PORT`
- `CODA_INFERENCE__LLM__PROVIDER` / `CODA_INFERENCE__LLM__MODEL`

You can still override them explicitly:

```bash
python -m coda.inference.agent --host 0.0.0.0 --port 5123 --provider openai --model gpt-5.4-mini
```

Then, in a separate terminal, start the web application:

```bash
set -a
source .env
set +a
python -m coda.app
```

This uses `CODA_APP__HOST`, `CODA_APP__PORT`, and `CODA_INFERENCE__URL` from the
exported environment. The optional RAG grounder also reads the
`CODA_GROUNDER__RAG__*` settings and `CODA_KG__URL`. With the default ports,
open `http://localhost:8000`. This command leaves TLS off unless
`CODA_APP__TLS=true`.

Phone or tablet on the same network
-----------------------------------

Because a phone or tablet browser will only allow microphone access for an
address that is `localhost` or served over HTTPS, TLS needs to be setup to use
the CODA app on another device on the same network. `startup.sh` and Docker
Compose serve the interview UI with TLS turned on by default, so the app can be
accessed over HTTPS on port 8000, using a certificate authority created on the
laptop. The first time the app is run with TLS, the certificate authority is
saved locally to the device running the app. The certificate authority is reused
when the app is restarted later, so a phone or tablet that already trusts the
authority does not need to install it again.

If TLS is not needed, set `CODA_APP__TLS=false` to keep the web app on HTTP.

### Step for first setup, with no certificate on the phone

1. Start CODA on the laptop with either `docker compose` or `./startup.sh`.
   Either will start with TLS on by default.
2. Connect the phone to the same network as the laptop. This could be on the
   same WiFi by connecting the phone to the laptop's WiFi hotspot.
3. Open the phone setup page at `http://<laptop-ip>:8001`. The laptop IP will be
   printed in the logs when the app is started. The page has the same
   installation instructions as step 4 below. It also has a download button
   for downloading the certificate to your phone.
4. Install the certificate on your phone
   - Android:
     - Navigate to Settings > Security (or Biometrics and security) >
       (Other security settings >) Install from device storage
   - iOS:
     - Follow the on-screen instructions to install the profile
     - Turn on full trust under Settings > General > About > Certificate Trust
       Settings
     - Under "Enable Full Trust for Root Certificates," locate the installed CA
       and toggle the switch to `On`.
5. Once installed, open the interview page by clicking the link at the bottom of
   the setup page, or go to `https://<laptop-ip>:8000`.
6. Once on the interview page, ensure that microphone access is allowed.
   Installing the certificate does not automatically grant microphone access. If
   the microphone button does nothing, set Microphone to Allow in the browser's
   site settings.

### Returning after CODA has been shut down

The phone or tablet already trusts the certificate authority at this point,
which means steps 3 and 4 above can be skipped, and you can go straight to the
app at `https://<laptop-ip>:8000` once the app has started.

Remote deployment notes
-----------------------

The browser UI uses microphone access via `getUserMedia`. Browsers generally
allow this on `localhost` and on secure origins served over HTTPS. The local
TLS setup is only intended for use when the phone or tablet share the same
network with the host machine running the app and will not work for internet
access.

For deployments over the internet:

- set `CODA_APP__TLS=false` to ensure the app is served over HTTP
- run the app behind a reverse proxy that terminates TLS
- expose the app over HTTPS. Do not publish the phone/tablet setup port (`8001`
  by default)
- keep `CODA_INFERENCE__URL` pointed at the internal inference service
- restrict the inference and Neo4j ports with host firewall rules or private
  networking

If `CODA_APP__TLS` is set to `false`, the provided Compose stack runs the
services over plain HTTP inside the Docker network. That is suitable behind a
reverse proxy, but not as the final internet-facing setup by itself. Compose
also publishes ports `5123`, `7474`, and `7687` on the Docker host by default,
and the current KG image has Neo4j authentication disabled. Do not expose those
ports directly to an untrusted network.
