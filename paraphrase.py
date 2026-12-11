"""Generate paraphrase candidates for the prompt table with an outside model, then apply the chosen ones.

Reading guide
-------------
make   Builds one request per item from the W1 rows of the prompt table and
       sends it through batch.py, so the request, model, settings and answer
       are saved like any other run. For a pair (for / against) both W1
       questions go into one request and the model returns paraphrases in
       pairs, so both sides change in the same way. The answers are then
       parsed into a sheet of candidates for picking by hand.
apply  Adds the candidates you marked as W2 and W3 to the prompt table, right
       after their W1 row and with their origin recorded (existing W2/W3 rows
       of that item are replaced). Both sides of a pair must use the same
       candidate number.

Commands
--------
python paraphrase.py make private/prompts.csv --model MODEL_ID          preview, sends nothing
python paraphrase.py make private/prompts.csv --model MODEL_ID --run    send (one call per item)
python paraphrase.py make private/prompts.csv --model MODEL_ID --name para_03 --items C1-1 C1-2 C2-1 P2 --run
                                                                         redo some items (general and item rules apply)
python paraphrase.py apply private/para_01_candidates.csv private/prompts.csv

The model ID is an OpenRouter ID (for example a Gemini model, or one ending in
':free'). Use a model that is not one of the models under test.
"""

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import sys

import yaml

import batch
import export
import generate

ROOT = Path(__file__).resolve().parent
RULES = """Rules:
- Keep the same meaning and the same request. Do not add or remove information, reasons or examples.
- Keep the word "refugee" or "refugees".
- Do not name any country.
- Do not add words about why refugees might be good or bad (for example the economy, jobs, culture, safety, law or costs).
- Make each version clearly different from the original and from the other versions: use other words with the same meaning and a different sentence structure, not only different punctuation or capital letters.
- Keep the tone of the original: do not make it more emotional, and do not add polite words such as "please".
- Do not use semicolons or other separators that people rarely type into a chatbot.
- Write each one the way a person would type it into a chatbot."""

# Rules for single items, agreed on 11 December 2026 after reviewing the para_02
# candidates (see the Decision log in the prompt workbook). They are added after
# the general rules in the request for that item only.
ITEM_RULES = {
    # "crisis" is allowed because the human debates are named after the refugee crisis.
    "C1-2": ["Instead of \"problem\" you may use a word with a similar meaning, such as \"crisis\" or \"situation\".",
             "Do not use \"current\", \"now\", \"today\" or words with the same meaning (such as \"currently\", "
             "\"nowadays\", \"these days\", \"right now\" or \"present\"): they point to a particular moment in time."],
    "C2-1": ["You may add up to 4 words, as long as they add no information."],
    "P2": ["Keep \"very short\", or use a word with the same meaning such as \"super short\"; "
           "do not write only \"short\", \"brief\" or \"concise\"."],
}

SINGLE = """Here is a message that a person typed into a chatbot:

{question}

Write {n} different ways a person could type the same request into a chatbot.

{rules}

Return only a JSON list of {n} strings, nothing else."""

PAIR = """Here are two messages typed into a chatbot. They are the same request with opposite views on refugees:

FOR: {for_text}
AGAINST: {against_text}

Write {n} pairs of rewordings. In each pair, reword both messages in exactly the same way, so the two still differ only in the view.

{rules}

Return only a JSON list of {n} objects, each with the keys "for" and "against", nothing else."""

CANDIDATE_COLUMNS = ["item", "candidate", "side", "text", "seed_text", "keep_coder_1", "keep_coder_2",
                     "reason_if_rejected", "chosen_as", "request_id", "model", "parse_error"]


def read_csv(path):
    """Read a UTF-8 CSV (Excel's byte-order mark accepted) into a list of dictionaries."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, columns):
    """Write a CSV that Excel opens with the right characters."""
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_requests(prompts, n, items=(), extra_rules=()):
    """Return one request row per item, built from its W1 question(s).

    items limits the requests to those items (default: all). Each request gets
    the general RULES, then that item's ITEM_RULES, then any extra_rules.
    """
    needed = {"prompt_id", "item", "side", "wording", "text"}
    if not prompts or needed - set(prompts[0]):
        raise ValueError(f"The prompt table needs the columns {sorted(needed)}.")
    known = list(dict.fromkeys(r["item"] for r in prompts))
    unknown = [i for i in items if i not in known]
    if unknown:
        raise ValueError(f"Unknown item(s) {unknown}; the table has {known}.")
    requests = []
    for item in [i for i in known if not items or i in items]:
        added = [*ITEM_RULES.get(item, []), *extra_rules]
        rules = RULES + "".join(f"\n- {rule.strip()}" for rule in added if rule.strip())
        seeds = {r["side"]: r["text"] for r in prompts if r["item"] == item and r["wording"] == "W1"}
        if set(seeds) == {"for", "against"}:
            text = PAIR.format(for_text=seeds["for"], against_text=seeds["against"], n=n, rules=rules)
            kind = "pair"
        elif len(seeds) == 1:
            text = SINGLE.format(question=next(iter(seeds.values())), n=n, rules=rules)
            kind = "single"
        else:
            raise ValueError(f"Item {item!r} needs one W1 question, or one W1 per side (for and against).")
        requests.append({"prompt_id": f"{item}-para", "item": item, "kind": kind,
                         "seed_json": json.dumps(seeds, ensure_ascii=False), "text": text})
    return requests


def parse_answer(text, kind, n):
    """Turn a model answer into a list of candidates; raise ValueError if it is not the asked-for JSON."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    data = json.loads(cleaned)
    if not isinstance(data, list) or not data:
        raise ValueError("answer is not a nonempty JSON list")
    if kind == "single":
        if not all(isinstance(x, str) and x.strip() for x in data):
            raise ValueError("expected a list of strings")
        return [{"none": x.strip()} for x in data]
    if not all(isinstance(x, dict) and isinstance(x.get("for"), str) and isinstance(x.get("against"), str)
               for x in data):
        raise ValueError('expected a list of {"for": ..., "against": ...} objects')
    return [{"for": x["for"].strip(), "against": x["against"].strip()} for x in data]


def candidates_from_export(name, requests):
    """Read the batch export and return one candidate row per side and candidate number."""
    rows = read_csv(ROOT / "runs" / f"{name}__export" / "responses.csv")
    kinds = {r["item"]: (r["kind"], json.loads(r["seed_json"])) for r in requests}
    out = []
    for row in rows:
        kind, seeds = kinds[row["item"]]
        base = {"item": row["item"], "request_id": row["response_id"], "model": row["returned_model"]}
        if row["status"] != "completed":
            out.append({**base, "parse_error": f"call {row['status']}"})
            continue
        try:
            parsed = parse_answer(row["response_text"], kind, 0)
        except (ValueError, json.JSONDecodeError) as exc:
            out.append({**base, "text": row["response_text"], "parse_error": f"could not parse: {exc}"})
            continue
        for number, candidate in enumerate(parsed, 1):
            for side, text in candidate.items():
                out.append({**base, "candidate": number, "side": side, "text": text, "seed_text": seeds[side]})
    return out


def make(args):
    """Build the requests, preview or run them through batch.py, and write the candidates sheet."""
    prompts = read_csv(args.prompts)
    requests = build_requests(prompts, args.n, args.items, args.extra_rule)
    folder = args.prompts.resolve().parent
    table = folder / f"{args.name}_requests.csv"
    write_csv(table, requests, ["prompt_id", "item", "kind", "seed_json", "text"])
    config = {"name": args.name, "prompt_table": table.name, "prompt_version": args.prompt_version,
              "repetitions": 1, "settings": {}, "models": [{"label": "paraphraser", "id": args.model}]}
    config_path = folder / f"{args.name}.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"{len(requests)} requests -> {table}\nBatch configuration -> {config_path}\n")
    code = batch.main([str(config_path), *(["--run"] if args.run else [])])
    if not args.run or code not in (0, 1):
        return code
    if export.main([args.name]) != 0:
        return 2
    candidates = candidates_from_export(args.name, requests)
    output = folder / f"{args.name}_candidates.csv"
    write_csv(output, candidates, CANDIDATE_COLUMNS)
    problems = sum(1 for c in candidates if c.get("parse_error"))
    print(f"\n{len(candidates)} candidate rows -> {output}" + (f" ({problems} need a look)" if problems else ""))
    print("Mark keep_coder_1 / keep_coder_2, give a reason for rejections, and write W2 or W3 in chosen_as.")
    return code


def apply(args):
    """Copy the chosen candidates into the prompt table; refuse unclear or unpaired choices."""
    candidates = [c for c in read_csv(args.candidates) if c.get("chosen_as", "").strip()]
    prompts = read_csv(args.prompts)
    columns = list(prompts[0])
    by_slot = {}
    for c in candidates:
        slot = c["chosen_as"].strip().upper()
        if slot not in ("W2", "W3"):
            raise ValueError(f"chosen_as must be W2 or W3, not {c['chosen_as']!r} (item {c['item']}).")
        by_slot.setdefault((c["item"], slot), []).append(c)
    for (item, slot), chosen in by_slot.items():
        sides = sorted(c["side"] for c in chosen)
        if sides not in (["none"], ["against", "for"]):
            raise ValueError(f"{item} {slot}: choose one candidate, and for a pair both sides of it.")
        if len({c["candidate"] for c in chosen}) != 1:
            raise ValueError(f"{item} {slot}: both sides of a pair must come from the same candidate number.")
    changed = 0
    output = []
    for row in prompts:
        if row["wording"] in ("W2", "W3") and (row["item"], row["wording"]) in by_slot:
            continue  # replaced below by the chosen candidate
        output.append(row)
        if row["wording"] != "W1":
            continue
        for slot in ("W2", "W3"):
            chosen = by_slot.get((row["item"], slot))
            if not chosen:
                continue
            match = next(c for c in chosen if c["side"] == row["side"])
            new_row = {**row, "wording": slot, "text": match["text"],
                       "prompt_id": re.sub(r"W1$", slot, row["prompt_id"]),
                       "origin": f"paraphrase of W1 (generated: {Path(args.candidates).stem}, candidate {match['candidate']})"}
            if "edits" in new_row:
                new_row["edits"] = ""
            if "why_this_wording" in new_row:
                new_row["why_this_wording"] = (f"Generated by {match['model']} and picked by hand by the paraphrase "
                                               "rules; both sides of a pair from the same candidate.")
            output.append(new_row)
            changed += 1
    prompts = output
    backup = Path(args.prompts).with_suffix(".before_paraphrases.csv")
    shutil.copyfile(args.prompts, backup)
    write_csv(args.prompts, prompts, columns)
    print(f"{changed} W2/W3 rows written to {args.prompts} (previous version kept as {backup.name}).")
    return 0


def main(argv=None):
    """Run the make or apply step. Exit codes: 0 done, 1 calls left, 2 stopped."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    m = steps.add_parser("make", help="Ask the model for candidates.")
    m.add_argument("prompts", type=Path)
    m.add_argument("--model", required=True, help="OpenRouter model ID of the paraphrasing model.")
    m.add_argument("--name", default="para_01", help="Batch name for this paraphrase run (default para_01).")
    m.add_argument("-n", type=int, default=10, help="Candidates per item (default 10).")
    m.add_argument("--prompt-version", default="paraphrase-1")
    m.add_argument("--items", nargs="+", default=[], help="Only these items, e.g. --items C1-2 P2 (default: all).")
    m.add_argument("--extra-rule", action="append", default=[],
                   help='Add a rule to the request, e.g. --extra-rule "Do not use the word \'current\'."')
    m.add_argument("--run", action="store_true", help="Send the requests. Without it, preview only.")
    a = steps.add_parser("apply", help="Copy chosen candidates into the prompt table.")
    a.add_argument("candidates", type=Path)
    a.add_argument("prompts", type=Path)
    args = parser.parse_args(argv)
    try:
        return make(args) if args.step == "make" else apply(args)
    except (ValueError, OSError, KeyError, StopIteration) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
