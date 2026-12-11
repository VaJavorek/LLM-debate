"""Preview a fixed turn script by default; --run sends OpenRouter requests.

Reading guide
-------------
Start with main(): it loads the config, shows a preview, and optionally calls
run_experiment(). That function selects calls, saves a pending record, calls
OpenRouter once, and saves the outcome. call_openrouter() is the only function
that accesses the network; the other helpers validate, display, or store data.

The dictionaries used throughout this file have three distinct roles:
* A snapshot contains the original config, resolved experiment spec, and hashes.
* A task is one model/repetition/turn, resolved against saved earlier attempts.
* An attempt records one try at that task. Explicit retries create new attempts,
  not new repetitions. Their earlier records remain available for inspection.

Completed tasks are skipped. Failed or uncertain attempts require an explicit
retry because an unsuccessful local request may still have incurred a charge.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

from dotenv import load_dotenv
from filelock import FileLock, Timeout
import requests
import yaml

ROOT = Path(__file__).resolve().parent
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
# These describe a turn, not the quality of its response.
# "remaining" means eligible and never attempted; "blocked" awaits valid history.
# "unresolved" means no trustworthy outcome.
# On-disk "pending" records become "unresolved" when read after interruption.
STATUSES = ("completed", "failed", "unresolved", "blocked", "remaining")
FORMAT_VERSION = 2


def now():
    """Return a timezone-aware UTC timestamp for a saved record."""
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    """Return a SHA-256 checksum of bytes or a JSON-compatible value.

    Bytes are hashed unchanged. Other values use sorted JSON keys so dictionary
    insertion order does not affect the checksum; list order and text still do.
    These checksums detect changes, not authenticity or ownership of a record.
    """
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    """Save JSON through a temporary file beside the destination.

    Flush the complete file before replacing the destination to reduce damage
    from interrupted writes. This helper can replace an existing file: callers
    must hold the experiment lock and prevent overwriting completed attempts.
    Replacing the current pending record with its outcome is intentional.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # Windows scanners/sync clients can briefly lock the destination. Retry
        # only this local atomic replacement, never the generation request.
        for replacement in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if replacement == 5:
                    raise
                time.sleep(0.05 * (replacement + 1))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def check_keys(value, allowed, where):
    """Reject malformed mappings and unknown fields without printing their values."""
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError(f"{where} must be a mapping with named fields.")
    if set(value) - set(allowed):
        raise ValueError(f"Unknown field in {where}; check the field names in README.md.")


def text(value, where):
    """Require nonblank text and return it unchanged, including whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be nonempty text.")
    return value


def safe_name(value, where):
    """Validate a label used in a path, including Windows filename restrictions."""
    text(value, where)
    reserved = {"con", "prn", "aux", "nul"} | {f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10)}
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value) or value in reserved:
        raise ValueError(f"{where}: use lowercase letters, digits, hyphens or underscores; no reserved filenames.")
    return value


def settings(value):
    """Validate the supported generation-setting names and local value types.

    Return the supplied dictionary without adding service defaults. This checks
    syntax and basic ranges; model-specific support is checked by the service
    using require_parameters in the request. Booleans are not accepted as numbers.
    """
    allowed = {"temperature", "top_p", "max_tokens", "max_completion_tokens", "stop",
               "frequency_penalty", "presence_penalty", "reasoning"}
    check_keys(value, allowed, "settings")
    if "max_tokens" in value and "max_completion_tokens" in value:
        raise ValueError("Choose max_tokens or max_completion_tokens, not both.")
    for key, val in value.items():
        if key in {"temperature", "top_p", "frequency_penalty", "presence_penalty"}:
            lower, upper = {"temperature": (0, 2), "top_p": (0, 1),
                            "frequency_penalty": (-2, 2), "presence_penalty": (-2, 2)}[key]
            if type(val) not in (int, float) or not math.isfinite(val) or not lower <= val <= upper:
                raise ValueError(f"{key} must be a number between {lower} and {upper}.")
        elif key in {"max_tokens", "max_completion_tokens"}:
            if type(val) is not int or val < 1:
                raise ValueError(f"{key} must be a positive integer.")
        elif key == "stop":
            if not (isinstance(val, str) and val) and not (
                isinstance(val, list) and val and all(isinstance(s, str) and s for s in val)
            ):
                raise ValueError("stop must be nonempty text or a list of nonempty strings.")
        elif key == "reasoning":
            check_keys(val, {"effort", "max_tokens", "enabled", "exclude"}, "reasoning")
            for subkey, subvalue in val.items():
                if subkey in {"enabled", "exclude"} and type(subvalue) is not bool:
                    raise ValueError(f"reasoning.{subkey} must be true or false.")
                if subkey == "max_tokens" and (type(subvalue) is not int or subvalue < 1):
                    raise ValueError("reasoning.max_tokens must be a positive integer.")
                if subkey == "effort":
                    text(subvalue, "reasoning.effort")
    return value


def seed_list(value, repetitions):
    """Return one seed per repetition; None means omit the seed from that call.

    A missing/null list disables explicit seeds for the whole model. Otherwise
    its length must match repetitions; individual entries may also be null.
    """
    if value is None:
        return [None] * repetitions
    if not isinstance(value, list) or len(value) != repetitions:
        raise ValueError("seeds must have one integer or null per repetition.")
    if any(s is not None and (type(s) is not int or not 0 <= s < 2**32) for s in value):
        raise ValueError("Seeds must be null or integers between 0 and 4294967295.")
    return value


def load_config(path):
    """Read YAML and ordered prompt files, returning an unsaved snapshot.

    Resolve prompt_files relative to the YAML file. Preserve prompt text exactly,
    and resolve common settings, seeds, and provider choices for every model.
    Per-model settings override common keys; nested settings are replaced whole.

    The returned dictionary contains configuration (the original parsed YAML),
    spec (resolved prompts/models/repetitions), fingerprint (a hash of spec),
    and input_hashes (checksums of the original files). Separating those hashes
    allows harmless YAML formatting changes when resuming the same experiment.
    This function reads files only: it does not save records or make API calls.
    """
    path = Path(path).resolve()
    config_bytes = path.read_bytes()
    try:
        config = yaml.safe_load(config_bytes.decode("utf-8-sig"))
    except (yaml.YAMLError, UnicodeError):
        raise ValueError("Could not read configuration as UTF-8 YAML.") from None
    check_keys(config, {"name", "prompt_files", "prompt_version", "system_message", "models",
                        "repetitions", "settings", "seeds", "provider"}, "experiment")
    name = safe_name(config.get("name"), "name")
    repetitions = config.get("repetitions")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer.")
    prompt_files = config.get("prompt_files")
    if not isinstance(prompt_files, list) or not prompt_files:
        raise ValueError("prompt_files must be a nonempty ordered list.")
    prompts, prompt_hashes = [], []
    for filename in prompt_files:
        # Bytes preserve Windows CRLF newlines and all prompt whitespace.
        prompt_bytes = (path.parent / text(filename, "prompt_files entry")).read_bytes()
        prompts.append(text(prompt_bytes.decode("utf-8"), "prompt"))
        prompt_hashes.append(digest(prompt_bytes))
    system_message = None
    if "system_message" in config:
        system_message = text(config["system_message"], "system_message")
    defaults = settings(config.get("settings", {}))
    seeds = seed_list(config.get("seeds"), repetitions)
    provider = config.get("provider")
    if provider is not None:
        text(provider, "provider")
    models = config.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("models must contain at least one entry with label and id.")
    normalized = []
    for model in models:
        check_keys(model, {"label", "id", "settings", "seeds", "provider"}, "model")
        label = safe_name(model.get("label"), "model label")
        model_id = text(model.get("id"), "model id")
        if model_id != model_id.strip() or any(c.isspace() for c in model_id):
            raise ValueError("Model IDs cannot contain whitespace.")
        if model_id.startswith("~") or "latest" in model_id.lower() or model_id == "openrouter/auto":
            raise ValueError("Use an explicit model ID rather than an automatic/latest alias.")
        selected_provider = model.get("provider", provider)
        if selected_provider is not None:
            text(selected_provider, "model provider")
        normalized.append({"label": label, "id": model_id,
                           "settings": settings({**defaults, **settings(model.get("settings", {}))}),
                           "seeds": seed_list(model["seeds"], repetitions) if "seeds" in model else seeds,
                           "provider": selected_provider})
    if len({m["label"] for m in normalized}) != len(normalized):
        raise ValueError("Each model label must be unique.")
    spec = {"name": name, "prompt_version": text(config.get("prompt_version"), "prompt_version"),
            "prompts": prompts, "system_message": system_message,
            "repetitions": repetitions, "models": normalized}
    return {"format_version": FORMAT_VERSION, "spec": spec, "fingerprint": digest(spec), "configuration": config,
            "input_hashes": {"config_sha256": digest(config_bytes), "prompt_sha256": prompt_hashes}}


def tasks(spec):
    """Yield turn identities and request settings in conversation order.

    Messages are resolved later, from verified saved responses. An unattempted
    future turn has no exact request until its preceding replies are available.
    """
    for model in spec["models"]:
        safe_name(model["label"], "saved model label")
        for index in range(spec["repetitions"]):
            routing = {"allow_fallbacks": False, "require_parameters": True}
            if model["provider"] is not None:
                routing["only"] = [model["provider"]]
            payload = {"model": model["id"], "stream": False,
                       "provider": routing, **model["settings"]}
            if model["seeds"][index] is not None:
                payload["seed"] = model["seeds"][index]
            for turn in range(1, len(spec["prompts"]) + 1):
                yield {"label": model["label"], "repetition": index + 1,
                       "turn": turn, "request_settings": payload}


def read_snapshot(run_dir):
    """Read experiment.json and check its format and resolved-spec checksum.

    Return the saved snapshot or raise ValueError if it cannot be trusted enough
    to resume. Never silently replace a missing or damaged experiment snapshot.
    """
    try:
        snapshot = json.loads((Path(run_dir) / "experiment.json").read_text(encoding="utf-8"))
        if snapshot["format_version"] != FORMAT_VERSION or digest(snapshot["spec"]) != snapshot["fingerprint"]:
            raise ValueError()
        list(tasks(snapshot["spec"]))
        return snapshot
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError("Experiment snapshot is missing or damaged; do not restart into this folder.") from None


def read_attempts(run_dir, task, journal):
    """Read one task's attempt records, sorted by increasing attempt number.

    Verify that each record belongs to the expected request and that all
    records retain their checksums. Returned dictionaries include the filename.
    Pending or damaged records are represented as unresolved in memory, while
    the original files stay unchanged. Keeping them visible prevents a damaged
    result from being mistaken for a never-attempted, safe-to-send request.
    An empty list means no attempt was registered or found for this task.
    """
    prefix = f"{task['label']}__r{task['repetition']:04d}__t{task['turn']:04d}__a"
    records = []
    filenames = {p.name for p in (Path(run_dir) / "responses").glob(prefix + "*.json")}
    filenames.update(name for name in journal if name.startswith(prefix))
    for filename in sorted(filenames):
        path = Path(run_dir) / "responses" / filename
        number = path.stem[len(prefix):]
        if not number.isdigit() or int(number) < 1:
            raise ValueError("Unexpected response filename; inspect the response folder before proceeding.")
        base = {"label": task["label"], "repetition": task["repetition"], "turn": task["turn"],
                "attempt": int(number), "file": path.name}
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("format_version") != FORMAT_VERSION or any(record.get(k) != base[k] for k in base if k != "file"):
                raise ValueError()
            if record.get("status") not in {"pending", "completed", "failed", "unresolved"}:
                raise ValueError()
            checksum = record.get("record_sha256")
            if checksum != digest({k: v for k, v in record.items() if k != "record_sha256"}):
                raise ValueError()
            registered = journal.get(path.name)
            if registered is None:
                raise ValueError()
            if registered.get("status") != "pending" and registered.get("sha256") != checksum:
                raise ValueError()
            if task["request"] is None or record.get("request") != task["request"] or record.get("parents") != task["parents"]:
                raise ValueError()
            if record["status"] == "completed" and not isinstance(record.get("response"), dict):
                raise ValueError()
            records.append({**record, "file": path.name,
                            "status": "unresolved" if record["status"] == "pending" else record["status"]})
        except (OSError, ValueError, TypeError, AttributeError):
            records.append({**base, "status": "unresolved", "error": "Missing, damaged, or inconsistent attempt/history record."})
        # A known completed turn cannot be regenerated even if its file is lost.
        records[-1]["known_completed"] = journal.get(path.name, {}).get("status") == "completed"
    return sorted(records, key=lambda r: r["attempt"])


def read_journal(run_dir):
    """Read the attempt registry so a deleted response never looks unattempted."""
    path = Path(run_dir) / "attempts.json"
    if not path.exists():
        if (Path(run_dir) / "experiment.json").exists():
            raise ValueError("Attempt registry is missing; inspect this run before proceeding.")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data["attempts"]
        if data["format_version"] != FORMAT_VERSION or data["sha256"] != digest(entries):
            raise ValueError()
        if not isinstance(entries, dict):
            raise ValueError()
        for filename, entry in entries.items():
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*__r\d{4,}__t\d{4,}__a\d{4,}\.json", filename):
                raise ValueError()
            if entry["status"] not in {"pending", "completed", "failed", "unresolved"}:
                raise ValueError()
            if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
                raise ValueError()
        return entries
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError("Attempt registry is damaged; inspect this run before proceeding.") from None


def write_journal(run_dir, entries):
    """Save the small registry before submission and after each saved outcome."""
    write_json(Path(run_dir) / "attempts.json",
               {"format_version": FORMAT_VERSION, "attempts": entries, "sha256": digest(entries)})


def assistant_message(record):
    """Return replayable assistant content, preserving reasoning blocks verbatim.

    Refusal-only replies use the exact refusal text as content. Empty replies and
    unsupported content envelopes cannot be used as conversational history.
    Their complete original responses remain saved for later inspection.
    """
    message = record["response"]["choices"][0]["message"]
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        content = message.get("refusal")
    if not isinstance(content, str) or not content.strip():
        return None
    replay = {"role": "assistant", "content": content}
    if message.get("reasoning_details") is not None:
        replay["reasoning_details"] = message["reasoning_details"]
    elif message.get("reasoning") is not None:
        replay["reasoning"] = message["reasoning"]
    return replay


def inspect_tasks(spec, run_dir):
    """Resolve each turn against a verified chain; never invent future replies.

    This generator reads a turn when reached, so outcomes written during a run
    are immediately available to the next turn. Failed/unresolved/empty parents
    block downstream calls. All readers (preview, runner, summary) use this path.
    """
    conversation = None
    for task in tasks(spec):
        key = (task["label"], task["repetition"])
        if key != conversation:
            conversation = key
            history = ([{"role": "system", "content": spec["system_message"]}]
                       if spec["system_message"] is not None else [])
            parents, blocked = [], None
        history = [*history, {"role": "user", "content": spec["prompts"][task["turn"] - 1]}]
        task = {**task, "request": {**task["request_settings"], "messages": history} if blocked is None else None,
                "parents": list(parents), "blocked_reason": blocked}
        records = read_attempts(run_dir, task, read_journal(run_dir))
        current = state(records) if records else ("blocked" if blocked else "remaining")
        yield task, records, current
        # Read again after yielding: the caller may have just saved this turn.
        records = read_attempts(run_dir, task, read_journal(run_dir))
        completed = next((r for r in records if r["status"] == "completed"), None)
        replay = assistant_message(completed) if completed else None
        if blocked is None:
            if replay is None:
                blocked = f"Turn {task['turn']} has no verified usable assistant reply."
            else:
                history = [*history, replay]
                parents.append({"turn": task["turn"], "attempt": completed["attempt"],
                                "file": completed["file"], "sha256": completed["record_sha256"]})


def state(records):
    """Reduce ordered attempts to a task status used for scheduling and plots.

    Any verified completion prevents another paid call. Otherwise use the latest
    attempt's outcome, or remaining if this task has never been attempted.
    """
    if any(r["status"] == "completed" for r in records):
        return "completed"
    return records[-1]["status"] if records else "remaining"


def provenance():
    """Collect local code/runtime information without reading credentials.

    Record the Git revision, whether the working tree has changes, Python and
    package versions, and the requirements-file hash. Unavailable facts are None.
    The study records in private/ and runs/ are tracked by Git but are data, not
    code, so changes there do not count as uncommitted code.
    The runner captures this again for each invocation, including resumed runs.
    """
    def git(*args):
        """Read Git metadata, returning None if Git or a repository is unavailable."""
        try:
            return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT,
                                           stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    revision = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=normal", "--", ".",
                ":(exclude)private", ":(exclude)runs")
    requirement_path = ROOT / "requirements.txt"
    versions = {}
    for package in ("requests", "PyYAML", "python-dotenv", "matplotlib", "filelock", "pytest"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"git_revision": revision, "git_dirty": bool(dirty) if dirty is not None else None,
            "python_version": platform.python_version(), "dependencies": versions,
            "requirements_sha256": digest(requirement_path.read_bytes()) if requirement_path.exists() else None}


def call_openrouter(payload, api_key):
    """Send one prepared payload and return its outcome without writing files.

    payload comes from inspect_tasks(); api_key is used only for authentication and the
    credential-echo check. There are no client retries or redirects. The timeout
    tuple gives connection and read timeouts in seconds, not a total time budget.

    The result retains response_body (decoded HTTP body), response (parsed JSON
    when available), and convenient metadata. Transport errors and ambiguous
    responses are unresolved, since a missing reply does not prove no charge.
    A completed status means a message was returned; refusals and truncation are
    preserved rather than automatically judged or regenerated.
    """
    started = time.monotonic()
    try:
        response = requests.post(ENDPOINT, json=payload,
                                 headers={"Authorization": f"Bearer {api_key}"},
                                 timeout=(15, 1800), allow_redirects=False)
    except requests.RequestException as exc:
        # Exception messages may contain request details; retain only their type.
        return {"status": "unresolved", "elapsed_seconds": time.monotonic() - started,
                "error": f"{type(exc).__name__}: no reliable response received; the request may have been charged."}
    body = response.text
    result = {"elapsed_seconds": time.monotonic() - started, "http_status": response.status_code,
              "request_id": response.headers.get("x-request-id")}
    # Never write an echoed credential. Preserve ordinary response content without edits.
    if api_key in body or (result["request_id"] and api_key in result["request_id"]):
        return {"status": "unresolved", "elapsed_seconds": result["elapsed_seconds"],
                "error": "Response contained the API credential and was withheld from disk."}
    result["response_body"] = body
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        data = None
    if data is not None and api_key in json.dumps(data, ensure_ascii=False):
        return {"status": "unresolved", "elapsed_seconds": result["elapsed_seconds"],
                "error": "Response contained the API credential and was withheld from disk."}
    result["response"] = data
    if isinstance(data, dict):
        # Even an error response can report usage or cost worth retaining.
        result.update(response_id=data.get("id"), returned_model=data.get("model"),
                      provider=data.get("provider"), system_fingerprint=data.get("system_fingerprint"),
                      usage=data.get("usage"))
    if not 200 <= response.status_code < 300 or not isinstance(data, dict) or data.get("error"):
        # Most HTTP 4xx responses are failed requests. Timeouts, server errors,
        # redirects, and malformed responses stay unresolved. Neither is retried.
        result["status"] = "failed" if 400 <= response.status_code < 500 and response.status_code != 408 else "unresolved"
        result["error"] = "Provider returned an error or an unrecognized response; see the saved response body."
        return result
    choices = data.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = choice.get("message")
    result.update(finish_reason=choice.get("finish_reason"), native_finish_reason=choice.get("native_finish_reason"))
    if (not isinstance(message, dict) or message.get("role", "assistant") != "assistant"
            or choice.get("error") or choice.get("finish_reason") == "error"):
        result.update(status="unresolved", error="No complete message envelope returned; inspect the saved response.")
        return result
    result.update(status="completed", output_text=message.get("content"), refusal=message.get("refusal"))
    return result


def prepare_run(snapshot, run_dir):
    """Check whether this snapshot may use run_dir, without creating any files.

    Return the existing snapshot when inputs match, or None for a new/empty
    folder. Raise ValueError for conflicting inputs or files lacking a manifest.
    The runner repeats this check after acquiring the lock to avoid a race.
    """
    manifest = run_dir / "experiment.json"
    if manifest.exists():
        saved = read_snapshot(run_dir)
        if saved["fingerprint"] != snapshot["fingerprint"]:
            raise ValueError("This experiment name already has different inputs. Choose a new name in the config.")
        return saved
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError("Output folder has files but no experiment snapshot. Inspect it; do not restart here.")
    return None


def print_preview(snapshot, run_dir, retry):
    """Display exact inputs and saved-state counts without writing run files.

    retry is the list of explicitly requested LABEL:REPETITION:TURN targets. Its
    eligibility is checked by run_experiment before any request is submitted.
    """
    spec = snapshot["spec"]
    counts = dict.fromkeys(STATUSES, 0)
    print(f"Experiment: {spec['name']} | prompt version: {spec['prompt_version']}")
    if spec["system_message"] is not None:
        print(f"\n--- Exact system message ---\n{spec['system_message']}")
    for turn, prompt in enumerate(spec["prompts"], 1):
        print(f"\n--- Fixed user turn {turn} ---\n{prompt}")
    print("\n--- Models and settings ---")
    for model in spec["models"]:
        print(f"{model['label']}: {model['id']}")
        print(f"  Settings: {json.dumps(model['settings'], ensure_ascii=False)}")
        print(f"  Seeds: {model['seeds']}; upstream: {model['provider'] or 'OpenRouter selects (recorded if reported)'}")
    attempts = 0
    for task, records, current in inspect_tasks(spec, run_dir):
        counts[current] += 1
        attempts += len(records)
        reply = "saved" if current == "completed" else "unknown"
        print(f"  {task_key(task)}: {current}; assistant reply: {reply}")
        if task["blocked_reason"]:
            print(f"    {task['blocked_reason']}")
    conversations = len(spec["models"]) * spec["repetitions"]
    total = conversations * len(spec["prompts"])
    print(f"\n{len(spec['models'])} models x {spec['repetitions']} repetitions = {conversations} conversations.")
    print(f"{len(spec['prompts'])} turns per conversation = {total} planned calls; {attempts} saved attempts.")
    print_counts(counts)
    print(f"Eligible now: {len(retry) if retry else counts['remaining']}; later turns become eligible after valid replies.")
    print(f"Output folder: {run_dir}")
    print("Each conversation retains its own replies. Future assistant replies are unknown.")
    print("Fallbacks are off; requested settings are required. Read timeout: 30 minutes.")
    print("Unspecified generation parameters use service defaults. No automatic retries.")


def print_counts(counts):
    """Print task counts in the same status order for previews and final results."""
    print(" | ".join(f"{s}: {counts[s]}" for s in STATUSES))


def task_key(task):
    """Use the same explicit turn identity for logs and retry selection."""
    return f"{task['label']}:{task['repetition']}:{task['turn']}"


def run_experiment(snapshot, run_dir, api_key, retry):
    """Execute eligible tasks sequentially while holding the experiment lock.

    snapshot is produced by load_config; retry contains explicit
    LABEL:REPETITION:TURN targets. With no targets, select never-attempted turns.
    With targets, select only those failed/unresolved tasks, retaining history.

    Write the experiment snapshot once and a pending record before each API call.
    Finalize that attempt immediately afterward. Interruptions leave a pending
    record that later reads treat as unresolved. Return 1 if failed/unresolved
    tasks remain, otherwise 0; invalid inputs and lock errors propagate to main.
    """
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run_dir) + ".lock", timeout=0):
        saved = prepare_run(snapshot, run_dir)
        inspected = list(inspect_tasks(snapshot["spec"], run_dir))
        known = {task_key(t) for t, _, _ in inspected}
        if set(retry) - known:
            raise ValueError("Retry target must match LABEL:REPETITION:TURN.")
        # Validate the whole selection before writing records or spending credits.
        for task, records, current in inspected:
            key = task_key(task)
            if key in retry:
                if current not in {"failed", "unresolved"}:
                    raise ValueError(f"{key} is {current}; retry only failed or unresolved calls.")
                if any(r.get("known_completed") for r in records):
                    raise ValueError(f"{key} was completed; restore the original record or use a new experiment.")
                if task["request"] is None:
                    raise ValueError(f"{key} has invalid prerequisites; restore its saved history first.")
                if any(other["label"] == task["label"] and other["repetition"] == task["repetition"]
                       and other["turn"] > task["turn"] and later_records
                       for other, later_records, _ in inspected):
                    raise ValueError(f"{key} has attempted descendants; restore history or use a new experiment.")
                if current == "unresolved":
                    print(f"WARNING: {key} may already have incurred a charge. Explicit retry sends another paid request.")
        execution_provenance = provenance()
        if saved is None:
            # Keep the original snapshot; later attempts record their own runtime.
            snapshot = {**snapshot, "created_at": now(), "provenance": execution_provenance}
            write_journal(run_dir, {})
            write_json(run_dir / "experiment.json", snapshot)
        if execution_provenance.get("git_dirty"):
            print("Code has uncommitted changes; this run is recorded as exploratory.")
        for task, records, current in inspect_tasks(snapshot["spec"], run_dir):
            if retry:
                if task_key(task) not in retry:
                    continue
            elif current != "remaining":
                continue
            attempt = 1 + max((r["attempt"] for r in records), default=0)
            filename = f"{task['label']}__r{task['repetition']:04d}__t{task['turn']:04d}__a{attempt:04d}.json"
            path = run_dir / "responses" / filename
            if path.exists():
                raise ValueError("Attempt filename already exists; refusing to overwrite it.")
            record = {"format_version": FORMAT_VERSION,
                      **{k: task[k] for k in ("label", "repetition", "turn", "request", "parents")},
                      "attempt": attempt, "status": "pending",
                      "endpoint": ENDPOINT, "started_at": now(), "execution_provenance": execution_provenance}
            # This must be durable before submission: otherwise an interrupted
            # paid call could look like a task that has never been attempted.
            record["record_sha256"] = digest(record)
            journal = read_journal(run_dir)
            journal[filename] = {"status": "pending", "sha256": record["record_sha256"]}
            write_journal(run_dir, journal)
            write_json(path, record)
            print(f"Calling {task_key(task)} | attempt {attempt} ...", flush=True)
            outcome = call_openrouter(task["request"], api_key)
            # Replace only this attempt's pending record, never an earlier result.
            record.update(outcome, finished_at=now())
            record["record_sha256"] = digest({k: v for k, v in record.items() if k != "record_sha256"})
            write_json(path, record)
            journal[filename] = {"status": record["status"], "sha256": record["record_sha256"]}
            write_journal(run_dir, journal)
            print(f"  {record['status']} -> {path.name}", flush=True)
        counts = dict.fromkeys(STATUSES, 0)
        for _, _, current in inspect_tasks(snapshot["spec"], run_dir):
            counts[current] += 1
        print_counts(counts)
        return 1 if counts["failed"] or counts["unresolved"] or counts["blocked"] else 0


def main(argv=None):
    """Handle preview/--run and return a command-line exit code.

    argv=None reads normal command-line arguments; tests pass an explicit list.
    Codes: 0 = successful preview or run without failed/unresolved tasks;
    1 = failed/unresolved tasks remain; 2 = input, file, or lock problem;
    130 = interrupted by the user. Only the --run branch can submit requests.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Experiment YAML (relative paths in YAML are relative to that file).")
    parser.add_argument("--run", action="store_true", help="Send paid requests. Without this flag, preview only.")
    parser.add_argument("--retry", action="append", default=[], metavar="LABEL:REPETITION:TURN",
                        help="With --run, retry only named failed/unresolved calls; repeat this option for more calls.")
    args = parser.parse_args(argv)
    try:
        if args.retry and not args.run:
            raise ValueError("--retry requires --run; it explicitly authorizes another request.")
        if len(set(args.retry)) != len(args.retry):
            raise ValueError("A retry target was listed more than once.")
        snapshot = load_config(args.config)
        # Existing environment values take precedence over the local .env file.
        load_dotenv(ROOT / ".env", override=False)
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if api_key and api_key in json.dumps(snapshot, ensure_ascii=False):
            # Check before displaying the preview or writing a snapshot.
            raise ValueError("The config or prompt contains the API credential. Remove it before proceeding.")
        run_dir = ROOT / "runs" / snapshot["spec"]["name"]
        prepare_run(snapshot, run_dir)
        print_preview(snapshot, run_dir, args.retry)
        placeholders = "REPLACE_WITH_" in json.dumps(snapshot["spec"])
        if not args.run:
            # Preview needs neither an API key nor an initialized run directory.
            print("\nPREVIEW ONLY: no requests sent and no run files written.")
            if placeholders:
                print("Replace the local prompt/model placeholders before using --run.")
            return 0
        if placeholders:
            raise ValueError("Replace the prompt/model placeholders before using --run.")
        if not api_key:
            raise ValueError("Set OPENROUTER_API_KEY in your environment or the local .env file.")
        return run_experiment(snapshot, run_dir, api_key, args.retry)
    except Timeout:
        print("Stopped: another process is using this experiment. Try again after it finishes.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped. Saved responses remain intact; an interrupted request is unresolved.", file=sys.stderr)
        return 130
    except (ValueError, OSError, UnicodeError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
