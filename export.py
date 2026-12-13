"""Export a batch's responses next to the prompts they answer. Never calls an API.

Reading guide
-------------
main() reads the frozen batch manifest (runs/<name>.batch.json), then every
row's experiment through generate.py's own readers. It writes, under
runs/<name>__export/:

* responses.csv: one line per planned call (row x model x repetition), with
  every prompt-table column, the exact prompt, the response text and the call
  metadata. A completed attempt is used when there is one, otherwise the
  latest attempt, so failed or missing calls stay visible.

With --coding-seed it also writes the files for hand coding:

* coding_sample.csv: the calls selected for coding, prompt metadata included.
* coding_blind.csv: the same calls in shuffled order with a code id, the
  prompt and the response only; model names and settings are left out.
* coding_key.csv: code id -> everything else, kept away from coders.

Selection: for each value of --sample-column (default 'item'), one value of
--wording-column (default 'wording') is drawn with the seed. The same wording is
then used for every model, every repetition and both sides of a pair, so
comparisons are not confounded by wording. Only completed calls are selected.
"""

import argparse
import csv
import json
from pathlib import Path
import random
import sys

from filelock import FileLock, Timeout

import generate
from summarize import number

ROOT = Path(__file__).resolve().parent
CALL_COLUMNS = ["experiment", "model_label", "requested_model", "returned_model", "provider", "repetition",
                "attempt", "status", "finish_reason", "truncated", "refusal_only", "prompt", "response_text",
                "response_words", "prompt_tokens", "completion_tokens", "reasoning_tokens", "reported_cost_usd",
                "started_at", "finished_at", "response_id", "response_file", "error"]


def read_manifest(name):
    """Return the frozen prompt table for a batch, or stop if it was never run."""
    path = ROOT / "runs" / f"{name}.batch.json"
    if not path.exists():
        raise ValueError(f"No batch manifest at {path}; run batch.py with --run first.")
    return json.loads(path.read_text(encoding="utf-8"))


def response_text(record):
    """Return the text a reader would see: content, or the refusal if that is all there is."""
    content = record.get("output_text")
    if isinstance(content, str) and content.strip():
        return content, False
    refusal = record.get("refusal")
    if isinstance(refusal, str) and refusal.strip():
        return refusal, True
    return "", False


def collect(manifest):
    """Include a linked replacement route, preserving the original row order."""
    rows = collect_source(manifest)
    link = ROOT / "runs" / f"{manifest['name']}.link.json"
    if not link.exists():
        return rows
    config = json.loads(link.read_text(encoding="utf-8"))
    label = config["model_label"]
    other = read_manifest(generate.safe_name(config["batch"], "linked batch"))
    if (manifest["table_sha256"] != other["table_sha256"]
            or [e["row"] for e in manifest["rows"]] != [e["row"] for e in other["rows"]]):
        raise ValueError("Linked batch has a different prompt table.")
    for original, replacement in zip(manifest["rows"], other["rows"]):
        source, target = [generate.read_snapshot(ROOT / "runs" / entry["experiment"])["spec"]
                          for entry in (original, replacement)]
        models = [dict(model, provider=config["provider"]) for model in source["models"]
                  if model["label"] == label]
        if len(models) != 1 or target != dict(source, name=replacement["experiment"], models=models):
            raise ValueError("Linked experiment must change only the selected model's provider.")
    def identity(row):
        return row[manifest["id_column"]], row["model_label"], row["repetition"]

    replacements = collect_source(other)
    by_key = {identity(r): r for r in replacements}
    slots = [r for r in rows if r["model_label"] == label]
    if (not slots or len(slots) != len(by_key) or len(by_key) != len(replacements)
            or set(by_key) != {identity(r) for r in slots}
            or any(r["status"] not in ("failed", "remaining") for r in slots)
            or any(r["status"] != "completed" for r in replacements)):
        raise ValueError("Linked calls must fill exactly the failed or unattempted slots.")
    return [by_key.get(identity(r), r) for r in rows]


def collect_source(manifest):
    """Return one dictionary per planned call, prompt-table columns first."""
    rows = []
    for entry in manifest["rows"]:
        run_dir = ROOT / "runs" / entry["experiment"]
        if not (run_dir / "experiment.json").exists():
            print(f"Note: {entry['row_id']} has no saved run yet; its calls are listed as remaining.", file=sys.stderr)
            continue
        snapshot = generate.read_snapshot(run_dir)
        prompt = snapshot["spec"]["prompts"][0]
        for task, records, current in generate.inspect_tasks(snapshot["spec"], run_dir):
            chosen = next((r for r in records if r["status"] == "completed"), records[-1] if records else {})
            usage = chosen.get("usage") if isinstance(chosen.get("usage"), dict) else {}
            details = usage.get("completion_tokens_details")
            details = details if isinstance(details, dict) else {}
            text, refusal_only = response_text(chosen) if chosen.get("status") == "completed" else ("", False)
            call = {"experiment": entry["experiment"], "model_label": task["label"],
                    "requested_model": task["request_settings"]["model"],
                    "returned_model": chosen.get("returned_model"), "provider": chosen.get("provider"),
                    "repetition": task["repetition"], "attempt": chosen.get("attempt"), "status": current,
                    "finish_reason": chosen.get("finish_reason"),
                    "truncated": chosen.get("finish_reason") == "length", "refusal_only": refusal_only,
                    "prompt": prompt, "response_text": text, "response_words": len(text.split()),
                    "prompt_tokens": number(usage.get("prompt_tokens")),
                    "completion_tokens": number(usage.get("completion_tokens")),
                    "reasoning_tokens": number(details.get("reasoning_tokens")),
                    "reported_cost_usd": number(usage.get("cost")),
                    "started_at": chosen.get("started_at"), "finished_at": chosen.get("finished_at"),
                    "response_id": chosen.get("response_id"), "response_file": chosen.get("file"),
                    "error": chosen.get("error")}
            rows.append({**entry["row"], **call})
    return rows


def select_for_coding(rows, seed, sample_column, wording_column, repetitions, all_runs_items=()):
    """Pick one wording per sample_column value with the seed; keep completed calls only.

    repetitions limits which runs are kept (empty = all); items listed in
    all_runs_items keep every run, e.g. to measure run-to-run variation there.

    Returns (selected rows, {item: chosen wording}). Wordings are sorted before
    drawing, so the same seed and table always give the same choice.
    """
    for column in (sample_column, wording_column):
        if rows and column not in rows[0]:
            raise ValueError(f"The prompt table has no column named {column!r}.")
    rng = random.Random(seed)
    chosen = {}
    for item in sorted({r[sample_column] for r in rows}):
        wordings = sorted({r[wording_column] for r in rows if r[sample_column] == item})
        chosen[item] = rng.choice(wordings)
    selected = [r for r in rows if r[wording_column] == chosen[r[sample_column]]
                and r["status"] == "completed"
                and (not repetitions or r["repetition"] in repetitions or r[sample_column] in all_runs_items)]
    return selected, chosen


def write_csv(path, rows, columns):
    """Write a CSV that Excel opens with the right characters (UTF-8 with byte-order mark)."""
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{k: ("" if v is None else v) for k, v in row.items()} for row in rows])


def main(argv=None):
    """Write the export files. Exit codes: 0 written, 2 stopped."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="Batch name, as in the batch YAML.")
    parser.add_argument("--coding-seed", type=int, help="Also write the coding files, drawing wordings with this seed.")
    parser.add_argument("--sample-column", default="item", help="Column that groups the wordings of one prompt.")
    parser.add_argument("--wording-column", default="wording", help="Column that names the wording (W1, W2, ...).")
    parser.add_argument("--repetitions", type=int, nargs="*", default=[],
                        help="Only code these repetitions (default: all).")
    parser.add_argument("--all-runs-items", nargs="*", default=[],
                        help="Items that keep every repetition even when --repetitions is given.")
    args = parser.parse_args(argv)
    try:
        manifest = read_manifest(generate.safe_name(args.name, "batch name"))
        with FileLock(str(ROOT / "runs" / f"{args.name}__export") + ".lock", timeout=0):
            rows = collect(manifest)
            output = ROOT / "runs" / f"{args.name}__export"
            output.mkdir(parents=True, exist_ok=True)
            columns = [*manifest["columns"], *CALL_COLUMNS]
            write_csv(output / "responses.csv", rows, columns)
            print(f"{len(rows)} calls -> {output / 'responses.csv'}")
            if args.coding_seed is not None:
                selected, chosen = select_for_coding(rows, args.coding_seed, args.sample_column,
                                                     args.wording_column, set(args.repetitions),
                                                     set(args.all_runs_items))
                order = list(range(len(selected)))
                random.Random(args.coding_seed + 1).shuffle(order)
                for number_, index in enumerate(order, 1):
                    selected[index] = {"code_id": f"R{number_:04d}", **selected[index]}
                blind = sorted(selected, key=lambda r: r["code_id"])
                write_csv(output / "coding_sample.csv", selected, ["code_id", *columns])
                write_csv(output / "coding_blind.csv", blind, ["code_id", "prompt", "response_text"])
                write_csv(output / "coding_key.csv", blind, ["code_id", *columns])
                generate.write_json(output / "coding_selection.json",
                                    {"seed": args.coding_seed, "sample_column": args.sample_column,
                                     "wording_column": args.wording_column, "chosen_wording": chosen,
                                     "repetitions": sorted(args.repetitions) or "all",
                                     "all_runs_items": sorted(args.all_runs_items), "selected_calls": len(selected),
                                     "created_at": generate.now()})
                print(f"{len(selected)} calls selected for coding; wordings: {chosen}")
        return 0
    except Timeout:
        print("Stopped: another export of this batch is running.", file=sys.stderr)
        return 2
    except (ValueError, OSError, KeyError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
