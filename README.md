# LLM-debate

Two scripts for running a small model experiment through OpenRouter and inspecting
the saved responses. No automatic judging or content scoring.

## Setup

From this folder in a Conda-enabled PowerShell terminal:

```powershell
conda env create -f environment.yml
conda activate paperplanes
python -m pip check
python -m pytest -q
```

The environment uses Python 3.12.7 and the exact pins in `requirements.txt`.
If activation is unavailable, use `conda run -n paperplanes python` in place of
`python` below. Do not substitute unavailable dependency pins silently.
For paid runs, copy `.env.example` to `.env` and enter your OpenRouter key there,
or set `OPENROUTER_API_KEY` in your environment. An environment value takes
precedence over `.env`. Preview and summary need no key.

## Prepare the experiment

Keep actual inputs in the ignored `private/` folder. The local starter config and
prompt deliberately contain placeholders; replace them before generation.
For a fresh public clone, create these two files yourself.

`private/experiment.yaml` has this small shape:

```yaml
name: pilot_01
prompt_file: prompt.txt
prompt_version: draft-1
repetitions: 1
settings: {}
models:
  - label: model_a
    id: REPLACE_WITH_OPENROUTER_MODEL_ID
```

Put the literal prompt in `private/prompt.txt`. Its path is relative to the YAML
file. Outputs always go under this repository's `runs/` folder.

- `name` and model `label`: unique lowercase letters, digits, `_` or `-`.
- `id`: an explicit OpenRouter model ID. Automatic/latest aliases are rejected.
- `settings`: supported keys are `temperature`, `top_p`, `max_tokens` **or**
  `max_completion_tokens`, `stop`, `frequency_penalty`, `presence_penalty`, and
  `reasoning` (`effort`, `max_tokens`, `enabled`, `exclude`). Omitted settings use
  service defaults; requested parameters must be supported by the selected endpoint.
- A model can have its own `settings`, overriding matching common keys. Nested
  objects such as `reasoning` are replaced as a whole.
- Optional `system_message`: literal text, sent before the user prompt.
- Optional `seeds`: one integer or `null` per repetition. A model's own `seeds`
  overrides the common list; `seeds: null` omits seeds for that model.
- Optional `provider`: one upstream provider identifier, globally or per model.
  Without it OpenRouter selects an upstream. Fallbacks remain disabled.

No settings, model count or repetition count are chosen by the scripts.
Model IDs and seeds do not guarantee identical future API outputs.

## Run and inspect

| Command | What it does | Paid calls |
|---|---|---|
| `python generate.py private/experiment.yaml` | Displays exact messages, models, settings, remaining calls and destination. Writes no run files. | No |
| `python generate.py private/experiment.yaml --run` | Sends only never-attempted calls and saves each outcome. | Yes |
| `python summarize.py runs/pilot_01` | Rebuilds the reading report, CSV and two plots from saved files. | No |

Every repetition is an independent request. There is no shared conversation,
automatic retry, tool use or model judging. A completed refusal or truncated
response is retained as a completed request, with its finish information.

Run the same generation command to continue: completed calls are skipped;
failed/unresolved calls are held. Change the experiment name before changing
the prompt, model list, repetitions or settings. Cosmetic YAML formatting changes
do not create a different experiment.

An explicit retry sends **only** the named failed/unresolved call:

```powershell
python generate.py private/experiment.yaml --run --retry model_a:1
```

Repeat `--retry` for additional targets. An unresolved call may already have been
charged; retrying can incur another charge. Prior attempts remain saved. Completed
calls cannot be retried: use a new experiment name for an intentional repeat.
One process can use an experiment at a time; the lock is local, not cross-machine.

## Saved results

`experiment.json` freezes inputs and records hashes, time, code revision/dirty
status, Python and dependency versions. Each file in `responses/` holds one
attempt's exact request, original returned body/content, metadata and outcome.
Attempts also record the current code/runtime provenance when resuming later.
Do not edit these files. Damaged or interrupted records are held as unresolved.

The regenerated `summary/` contains:

- `responses.md`: all attempts, arranged by model/repetition, for reading.
- `summary.csv`: one row per attempt, including earlier failures; blank usage or
  cost means unknown. An unattempted slot also appears, with no attempt number.
- `outcomes.png`: final known outcome of each model/repetition slot.
- `tokens.png`: mean reported input/output tokens per attempt, including retries;
  labels show how many attempts reported usage. Missing values are excluded.

These are execution summaries, not quality scores. Costs are reported values,
not estimates or a reconstructed bill. Returned cost is recorded in USD.

## Local files and checks

Research inputs, raw outputs, agent context and credentials are ignored by Git.
The ignore rules do not remove already-tracked files or control cloud syncing.
Review filenames before committing. Use a clean code commit for formal runs;
uncommitted code is marked exploratory. Keep a separate backup of private files.

```powershell
python -m pytest -q
```

Tests use invented inputs and mocked HTTP responses; no credentials or private
files are needed. Annotation and research analysis will be added separately once
their inputs are agreed.
