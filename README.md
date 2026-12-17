# LLM-debate

Scripts for running a small model experiment through OpenRouter and inspecting
the saved responses. No automatic judging or content scoring.

For the prompt-table experiment (many one-turn prompts) see
[Prompt tables](#prompt-tables-many-one-turn-prompts).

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

Keep actual inputs in the `private/` folder. Create a configuration and
one UTF-8 text file for each user turn. The following example is invented.

`private/experiment.yaml` has this small shape:

```yaml
name: pilot_01
prompt_files:
  - opening.txt
  - followup.txt
prompt_version: draft-1
repetitions: 1
settings: {}
models:
  - label: model_a
    id: REPLACE_WITH_OPENROUTER_MODEL_ID
```

For example, `opening.txt` could contain "Should the moon village use bells?"
and `followup.txt` could contain "Suggest another way to signal the moonrise."
`prompt_files` is required, ordered and nonempty. Each file supplies one fixed
user turn, preserving whitespace and newlines. Paths resolve relative to the YAML
file. A single-question experiment uses a one-item list; there is no `prompt_file`
interface. Outputs always go under this repository's `runs/` folder.

- `name` and model `label`: unique lowercase letters, digits, `_` or `-`.
- `id`: an explicit OpenRouter model ID. Automatic/latest aliases are rejected.
- `settings`: supported keys are `temperature`, `top_p`, `max_tokens` **or**
  `max_completion_tokens`, `stop`, `frequency_penalty`, `presence_penalty`, and
  `reasoning` (`effort`, `max_tokens`, `enabled`, `exclude`). Omitted settings use
  service defaults; requested parameters must be supported by the selected endpoint.
- A model can have its own `settings`, overriding matching common keys. Nested
  objects such as `reasoning` are replaced as a whole.
- Optional `system_message`: literal text, preceding each conversation's history.
- Optional `seeds`: one integer or `null` per repetition. A model's own `seeds`
  overrides the common list; `seeds: null` omits seeds for that model. If supplied,
  the repetition's seed is used on every turn of that conversation.
- Optional `provider`: one upstream provider identifier, globally or per model.
  Without it OpenRouter selects an upstream. Fallbacks remain disabled.
  Base provider slugs may include endpoint variants; consult current routing
  metadata before estimating costs.

No settings, model count or repetition count are chosen by the scripts.
Model IDs and seeds do not guarantee identical future API outputs.
Before executing an experiment, check the public OpenRouter model/endpoint
metadata for availability, supported parameters, token limits, routing and prices.
Save a dated cost estimate under `private/`, including reasoning and repeated
history. Preview does not fetch metadata, predict token usage or enforce a budget.

## Run and inspect

| Command | What it does | Paid calls |
|---|---|---|
| `python generate.py private/experiment.yaml` | Displays the fixed script, settings, conversations, turn statuses and destination. Writes no run files. | No |
| `python generate.py private/experiment.yaml --run` | Sends eligible never-attempted turns in conversation order and saves each outcome. | Yes |
| `python summarize.py runs/pilot_01` | Rebuilds the reading report, CSV and two plots from saved files. | No |

Each model/repetition starts a separate conversation. Its fixed user turns are
sent in order with its own verified preceding assistant replies. Models run
sequentially, with no history shared between conversations. Future replies remain
unknown in previews; the script never adapts user prompts to generated answers.

There are no automatic retries, tool calls or content judging. Connection timeout
is 15 seconds; response read timeout is 30 minutes. A timeout remains unresolved
because the request may have been charged. Refusals and truncated answers are
saved as completed turns and their usable text is carried forward unchanged.
For a refusal-only response, the exact refusal text becomes assistant content.
Returned `reasoning_details` blocks retain their contents and order in history;
plain `reasoning` is retained when structured blocks are absent. Empty or unusable
responses remain saved and block later turns in that conversation.

Run the same generation command to continue: completed calls are skipped;
failed/unresolved calls and their downstream turns are held. Other conversations
may proceed. Change the experiment name before changing the script, model list,
repetitions or settings. Cosmetic YAML formatting changes
do not create a different experiment.

An explicit retry sends **only** the named failed/unresolved call:

```powershell
python generate.py private/experiment.yaml --run --retry model_a:1:2
```

Targets always use `LABEL:REPETITION:TURN`, with numbers starting at 1.
Repeat `--retry` for additional targets. Only named turns are sent; use the normal
`--run` command afterward to continue eligible later turns. An unresolved call may already have been
charged; retrying can incur another charge. Prior attempts remain saved. Completed
calls cannot be retried: use a new experiment name for an intentional repeat.
Damaged history must be restored before continuing; attempts with recorded
descendants cannot be retried into a different conversation history. The attempt
registry also prevents a deleted completed response from being regenerated.
One process can use an experiment at a time; the lock is local, not cross-machine.

## Prompt tables (many one-turn prompts)

For the main experiment every prompt is sent on its own, as a single user
message with no earlier turns. Put the prompts in a UTF-8 CSV under `private/`
(Excel: *Save as → CSV UTF-8*), one row per prompt. `prompt_id` (unique) and
`text` (sent exactly as written) are required; every other column, such as
`item`, `condition`, `side`, `wording`, `origin`, is kept as metadata and never
sent. Copy `batch.example.yaml` to `private/batch.yaml` and fill in the models.

| Command | What it does | Paid calls |
|---|---|---|
| `python batch.py private/batch.yaml` | Writes one experiment YAML and prompt file per row under `private/generated/<name>/` and previews all of them. Writes nothing under `runs/`. | No |
| `python batch.py private/batch.yaml --run` | Runs every row through `generate.py` (experiment `<name>--<row id>`). The first run freezes the table in `runs/<name>.batch.json`. | Yes |
| `python batch.py private/batch.yaml --run --retry P1-for-W2:claude:2:1` | Retries one failed/unresolved call of one row. | Yes |
| `python export.py main_01` | Writes `runs/main_01__export/responses.csv`: one line per call with all prompt columns, the prompt, the response text and the call metadata. | No |
| `python export.py main_01 --coding-seed 2027 --repetitions 1 --all-runs-items C1-1 C1-2` | Also writes the coding files: one wording per `item` drawn with the seed and used for every model, repetition and side; here run 1 of every item plus all runs of C1-1 and C1-2; `coding_blind.csv` (code id, prompt, response; no model) and `coding_key.csv`. | No |
| `python paraphrase.py make private/prompts.csv --model MODEL_ID` | Builds one paraphrase request per item from the W1 rows (both sides of a pair in one request, so they are reworded the same way) and previews it. Use a model that is not under test, e.g. a Gemini model or an ID ending in `:free`. The rules sent with every request (`RULES`) and the extra rules for single items (`ITEM_RULES`) are at the top of `paraphrase.py`; `--items` redoes only some items. | No |
| `python paraphrase.py make private/prompts.csv --model MODEL_ID --run` | Sends the requests through `batch.py` (batch `para_01`, logged like any run) and writes `private/para_01_candidates.csv`: one line per candidate and side, with columns for two coders and `chosen_as`. | Yes |
| `python paraphrase.py apply private/para_01_candidates.csv private/prompts.csv` | Adds the candidates marked W2 and W3 after their W1 row, with their origin; both sides of a pair must use the same candidate. The old table is kept as `prompts.before_paraphrases.csv`. | No |

If a model's original route failed, a completed single-model batch on another
provider can fill that model's slots. Use the same prompt table and generation
settings. For example, save `{"batch":"alternate","model_label":"beta","provider":"Example"}`
as `runs/main_01.link.json`. Export verifies the linked settings and accepts
only failed or unattempted original slots. The combined CSV and coding files
retain the source experiment for each response. The original batch preview
still shows its own attempts. Paid batch execution is disabled for the linked
parent to avoid duplicate calls.

Saving, resuming, retries and the no-automatic-retry rule are those of
`generate.py`; a changed table under the same batch name is refused. Use a new
batch name for a new version of the prompts.

## Saved results

`experiment.json` freezes inputs and records hashes, time, code revision/dirty
status, Python and dependency versions. Each file in `responses/` holds one
attempt's model/repetition/turn identity, exact request, parent-attempt hashes,
original returned body/content, usage, finish reason, metadata and outcome.
All records use format version 2, including one-turn experiments. Filenames use
`LABEL__r0001__t0001__a0001.json`. There is no legacy record reader.
`attempts.json` registers each attempt before submission, alongside its pending
record. Outcomes are saved immediately and indexed afterward. A crash at either
write boundary holds that attempt rather than silently repeating it.
Attempts also record the current code/runtime provenance when resuming later.
Do not edit these files. Damaged or interrupted records are held as unresolved.

The regenerated `summary/` contains:

- `responses.md`: all attempts, arranged by model → conversation → turn → attempt,
  with fixed prompts, blocked states, finish information and reported usage/cost.
- `summary.csv`: one row per attempt, including earlier failures; blank usage or
  cost means unknown, including unreported reasoning tokens. An unattempted turn
  also appears, with no attempt number and a remaining or blocked state.
- `outcomes.png`: final known outcome of each planned turn. Turns within a
  conversation are dependent; attempts and conversations are different units.
- `tokens.png`: mean reported input/output tokens per attempt, including retries;
  labels show how many attempts reported usage. Missing values are excluded.

These are execution summaries, not quality scores. Costs are reported values,
not estimates or a reconstructed bill. Returned cost is recorded in USD.

## Local files and checks

Keep credentials, agent context, study inputs and run outputs local. Git ignores
`private/`, `runs/` and `data/`. Back up these directories separately. Review
material selected for a future release before adding it to a public path.
For formal runs, use a clean code commit. The runner excludes changes in
`private/` and `runs/` when checking for uncommitted code.

```powershell
python -m pytest -q
```

Tests use invented inputs and mocked HTTP responses; no credentials or private
files are needed. Annotation and research analysis will be added separately once
their inputs are agreed.


## Segment a completed export

Run `python segment.py runs/example__export` after exporting a complete batch.
For an independent second batch, pass `--offset N` where N is the number of
response IDs already assigned. Use `--headings private/headings.txt` for
additional exact heading lines. The default shuffle seed is 2027.

The command rebuilds three UTF-8 CSVs in the export folder. Keep annotations
in a separate copy. The unit IDs are independent of export.py sample IDs.

- `units_blind.csv` contains ordered text spans within shuffled responses.
- `units_context.csv` retains excluded headings, separators and table headers.
- `units_key.csv` maps anonymous IDs to the original records. Keep it private.

Start and end are zero-based character offsets in the original response, with
end excluded. The splitter keeps multi-sentence bullets intact and joins
lists that complete a sentence. Review flags identify provisional choices,
including table rows and closing offers. Check them before coding.

## Optional coding model selection

Run `python selection.py` for an offline count. Supply
`private/selection/tuning.json` and one UTF-8 system prompt per variant
(e.g. `A.txt`). Use simple alphanumeric names for variants and model aliases.
Each model entry gives the OpenRouter ID, endpoint tag, reported provider
name, precision, and maximum input and output prices in USD per million
tokens. For example, an invented configuration looks like this.

```json
{
  "models": {"demo": ["example/model", "host/tag", "Host", "fp8", 1, 2]},
  "variants": ["A"],
  "settings": {"temperature": 0, "max_tokens": 256},
  "units": [{"id": "u1", "user": "The sky is clear."}],
  "reference": {"u1": ["WEATHER"]},
  "frames": ["WEATHER", "NONE"],
  "narratives": ["SPECIFIC", "GENERAL"],
  "margin": 0.01
}
```

Only system prompts and user text go into messages. Ask for a JSON object
with a list of `frames` or the sole code `NONE`, plus a `narrative` code
(null for NONE). Include all evaluated codes in `frames`.

`python selection.py --run --max-usd 3.50` incurs charges. The budget
check estimates pending costs. Use `--limit N` to submit at most N new
requests. The runner freezes inputs under ignored `runs/selection/` and
resumes unattempted requests only. Inspect unresolved responses manually.
For confirmed HTTP rejections only, use `--run --retry demo_A_0000`.
Never delete a prior attempt to force a retry.

`python score_selection.py` checks coverage and writes private scores
and predictions to `runs/selection/scores.json`. Frame micro-F1 includes
NONE. Macro-F1 averages reference-supported labels. Narrative inconsistencies
are counted separately. Within the specified absolute margin of the highest
micro-F1, prefer lower total model cost across the balanced variants, then
the shorter system prompt in characters. No held-out evaluation runs here.

## Checking the selected coder

After tuning, place test.json, llm.json and stability.json in the ignored
private/check directory. Each file contains units in the tuning format,
a groups mapping from unit ID to source, and a reference mapping from ID
to codes. Use an empty reference mapping for stability. Repeated units
must preserve both IDs and text. Only the unit text and selected system
prompt are sent as messages.

- Run `python coding_check.py` to validate the selection and preview counts offline.
- `python coding_check.py --run --max-usd 2.90` incurs charges. It processes
  the held-out split, generated units, then repeated units, with one shared
  budget. Keep the same budget when resuming. Unresolved attempts stop the run.
  For confirmed HTTP rejections, specify e.g.
  `--run --stage test --retry demo_A_0000`, then resume normally.
  The generated-text stage also permits explicitly named retries for empty
  length-limited replies, up to three attempts total. Prior costs are retained.
- `python score_check.py` reads the three verified snapshots offline and
  rebuilds summary.csv, frames.csv and units.csv in ignored runs/check.
  This directory also holds the frozen plan, requests, raw responses and
  usage. Keep it private.

The test comparison uses held-out reference coding. The generated-text
comparison measures agreement with existing coding. Stability compares the
repeat with the first prediction. Exact agreement requires identical sets.
The supplementary micro-F1 removes NONE from the label list while retaining
all units. Group scores merge the first two characters of each substantive
code. When examples include lines prefixed with "Sentence before: " and
targets end with "Code only the marked unit: " followed by text, a sensitivity
row excludes exact target matches to those context lines.
