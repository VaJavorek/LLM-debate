"""Run a prompt table: every row becomes its own one-turn experiment.

Reading guide
-------------
main() reads a batch YAML and its prompt table (CSV), writes one small
experiment YAML and prompt file per row under private/generated/<name>/, and
then hands each of them to generate.py. Saving, resuming, locking and retrying
follow generate.py exactly; this file adds no new way of calling a model.

Every row is a separate conversation with a single user message, so no answer
can influence the next prompt. Each row's experiment is named
<batch name>--<row id> and saves under runs/ as usual. On the first --run, a
batch manifest (runs/<batch name>.batch.json) freezes the prompt table, so
export.py can later join every response to the row it answers.

Commands
--------
python batch.py private/batch.yaml                      preview, sends nothing
python batch.py private/batch.yaml --run                send never-attempted calls
python batch.py private/batch.yaml --run --retry ID:LABEL:REPETITION:TURN
"""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys

from dotenv import load_dotenv
from filelock import Timeout
import yaml

import generate

ROOT = Path(__file__).resolve().parent
BATCH_FORMAT = 1
PASSED_ON = ("prompt_version", "system_message", "models", "repetitions", "settings", "seeds", "provider")


def row_slug(value):
    """Turn a row id such as 'P1-for-W2' into a lowercase name part ('p1-for-w2')."""
    slug = re.sub(r"[^a-z0-9_-]+", "-", value.strip().lower()).strip("-_")
    if not slug:
        raise ValueError(f"Row id {value!r} has no letters or digits.")
    return slug


def read_table(path, id_column, text_column):
    """Read the prompt table and return (columns, rows, raw bytes).

    The file must be UTF-8 CSV (Excel's 'CSV UTF-8' works: the byte-order mark
    is accepted). Every row needs a unique, nonblank id and nonblank prompt text.
    Text is kept exactly as written; all other columns are carried along as
    metadata and never sent to a model.
    """
    raw = Path(path).read_bytes()
    try:
        reader = csv.DictReader(raw.decode("utf-8-sig").splitlines(keepends=True))
        rows = [dict(row) for row in reader]
    except (UnicodeError, csv.Error):
        raise ValueError("Could not read the prompt table as UTF-8 CSV.") from None
    columns = reader.fieldnames or []
    for column in (id_column, text_column):
        if column not in columns:
            raise ValueError(f"The prompt table has no column named {column!r}.")
    if not rows:
        raise ValueError("The prompt table has no rows.")
    seen = {}
    for number, row in enumerate(rows, 2):
        if None in row:
            raise ValueError(f"Row {number} of the prompt table has more cells than the header.")
        row_id = (row[id_column] or "").strip()
        if not row_id:
            raise ValueError(f"Row {number} of the prompt table has no id.")
        generate.text(row[text_column], f"prompt text in row {number}")
        slug = row_slug(row_id)
        if slug in seen:
            raise ValueError(f"Rows {seen[slug]} and {number} have the same id after lowercasing: {row_id!r}.")
        seen[slug] = number
    return columns, rows, raw


def load_batch(path):
    """Read the batch YAML and prompt table; return a plan without writing files.

    The plan lists, for each row, the experiment name and the exact experiment
    configuration that generate.py will receive. Fields shared with generate.py
    (models, settings, repetitions, seeds, provider, system_message,
    prompt_version) are passed on unchanged and validated there.
    """
    path = Path(path).resolve()
    try:
        config = yaml.safe_load(path.read_bytes().decode("utf-8-sig"))
    except (yaml.YAMLError, UnicodeError):
        raise ValueError("Could not read the batch configuration as UTF-8 YAML.") from None
    generate.check_keys(config, {"name", "prompt_table", "id_column", "text_column", *PASSED_ON}, "batch")
    name = generate.safe_name(config.get("name"), "batch name")
    id_column = config.get("id_column", "prompt_id")
    text_column = config.get("text_column", "text")
    table_path = path.parent / generate.text(config.get("prompt_table"), "prompt_table")
    columns, rows, raw = read_table(table_path, id_column, text_column)
    shared = {key: config[key] for key in PASSED_ON if key in config}
    plan = []
    for row in rows:
        experiment = f"{name}--{row_slug(row[id_column])}"
        generate.safe_name(experiment, f"experiment name for row {row[id_column]!r} (shorten the batch name or id)")
        plan.append({"row_id": row[id_column].strip(), "experiment": experiment, "row": row,
                     "config": {"name": experiment, "prompt_files": [f"{row_slug(row[id_column])}.txt"], **shared},
                     "prompt": row[text_column]})
    return {"name": name, "batch_file": path, "table_file": table_path, "id_column": id_column,
            "text_column": text_column, "columns": columns, "table_sha256": generate.digest(raw),
            "rows": plan}


def write_inputs(batch):
    """Write each row's prompt file and experiment YAML under private/generated/<name>/.

    These are inputs, not results: rewriting them with the same content is
    harmless, and a changed table is caught later by generate.py's checks.
    Returns the list of (row plan, YAML path) pairs.
    """
    folder = batch["batch_file"].parent / "generated" / batch["name"]
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for item in batch["rows"]:
        prompt_path = folder / item["config"]["prompt_files"][0]
        prompt_path.write_bytes(item["prompt"].encode("utf-8"))
        yaml_path = prompt_path.with_suffix(".yaml")
        yaml_path.write_text(yaml.safe_dump(item["config"], allow_unicode=True, sort_keys=False), encoding="utf-8")
        written.append((item, yaml_path))
    return written


def manifest_path(name):
    """Return where the frozen prompt table for this batch is saved."""
    return ROOT / "runs" / f"{name}.batch.json"


def check_manifest(batch):
    """Refuse to continue a batch whose prompt table has changed since its first run."""
    path = manifest_path(batch["name"])
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("table_sha256") != batch["table_sha256"] or [r["experiment"] for r in saved["rows"]] != [
            r["experiment"] for r in batch["rows"]]:
        raise ValueError("This batch name was already run with a different prompt table. Choose a new batch name.")
    return saved


def save_manifest(batch):
    """Freeze the prompt table (all columns) and the row-to-experiment mapping."""
    if manifest_path(batch["name"]).exists():
        return
    generate.write_json(manifest_path(batch["name"]), {
        "batch_format": BATCH_FORMAT, "name": batch["name"], "created_at": generate.now(),
        "id_column": batch["id_column"], "text_column": batch["text_column"], "columns": batch["columns"],
        "table_file": batch["table_file"].name, "table_sha256": batch["table_sha256"],
        "rows": [{"row_id": r["row_id"], "experiment": r["experiment"], "row": r["row"]} for r in batch["rows"]]})


def preview(written):
    """Print the shared settings once and one status line per row; write nothing to runs/."""
    first = generate.load_config(written[0][1])["spec"]
    print(f"Prompt version: {first['prompt_version']} | repetitions: {first['repetitions']}")
    if first["system_message"] is not None:
        print(f"System message: {first['system_message']!r}")
    for model in first["models"]:
        print(f"{model['label']}: {model['id']} | settings: {json.dumps(model['settings'])} | seeds: {model['seeds']}")
    totals = dict.fromkeys(generate.STATUSES, 0)
    for item, yaml_path in written:
        snapshot = generate.load_config(yaml_path)
        run_dir = ROOT / "runs" / snapshot["spec"]["name"]
        generate.prepare_run(snapshot, run_dir)
        counts = dict.fromkeys(generate.STATUSES, 0)
        for _, _, current in generate.inspect_tasks(snapshot["spec"], run_dir):
            counts[current] += 1
            totals[current] += 1
        done = " ".join(f"{k}={v}" for k, v in counts.items() if v)
        print(f"  {item['row_id']}: {item['prompt']!r} -> {done}")
    calls = len(written) * len(first["models"]) * first["repetitions"]
    print(f"\n{len(written)} prompts x {len(first['models'])} models x {first['repetitions']} repetitions = {calls} calls.")
    generate.print_counts(totals)


def main(argv=None):
    """Preview or run a batch. Exit codes follow generate.py (0 ok, 1 calls left, 2 stopped, 130 interrupted)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="Batch YAML; prompt_table is relative to this file.")
    parser.add_argument("--run", action="store_true", help="Send paid requests. Without this flag, preview only.")
    parser.add_argument("--retry", action="append", default=[], metavar="ID:LABEL:REPETITION:TURN",
                        help="With --run, retry one failed/unresolved call of the row with this id.")
    args = parser.parse_args(argv)
    try:
        if args.retry and not args.run:
            raise ValueError("--retry requires --run; it explicitly authorizes another request.")
        batch = load_batch(args.config)
        load_dotenv(ROOT / ".env", override=False)
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if api_key and api_key in json.dumps([r["row"] for r in batch["rows"]], ensure_ascii=False):
            raise ValueError("The prompt table contains the API credential. Remove it before proceeding.")
        check_manifest(batch)
        written = write_inputs(batch)
        preview(written)
        if not args.run:
            print("\nPREVIEW ONLY: no requests sent and nothing written under runs/.")
            return 0
        if (ROOT / "runs" / f"{batch['name']}.link.json").exists():
            raise ValueError("This batch has a linked export. Refusing to duplicate linked calls.")
        retries = {}
        for target in args.retry:
            row_id, _, rest = target.partition(":")
            match = [r for r in batch["rows"] if row_slug(r["row_id"]) == row_slug(row_id)]
            if not match or not rest:
                raise ValueError("Retry target must be ID:LABEL:REPETITION:TURN with an id from the table.")
            retries.setdefault(match[0]["experiment"], []).append(rest)
        snapshots = [(item, generate.load_config(p)) for item, p in written]
        if "REPLACE_WITH_" in json.dumps([s["spec"] for _, s in snapshots]):
            raise ValueError("Replace the model placeholders before using --run.")
        if not api_key:
            raise ValueError("Set OPENROUTER_API_KEY in your environment or the local .env file.")
        save_manifest(batch)
        worst = 0
        for number, (item, snapshot) in enumerate(snapshots, 1):
            retry = retries.get(item["experiment"], [])
            if args.retry and not retry:
                continue
            print(f"\n=== Prompt {number}/{len(snapshots)}: {item['row_id']} ===", flush=True)
            worst = max(worst, generate.run_experiment(snapshot, ROOT / "runs" / snapshot["spec"]["name"], api_key, retry))
        return worst
    except Timeout:
        print("Stopped: another process is using one of these experiments. Try again after it finishes.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped. Saved responses remain intact; an interrupted request is unresolved.", file=sys.stderr)
        return 130
    except (ValueError, OSError, UnicodeError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
