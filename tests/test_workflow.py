import csv
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from filelock import FileLock
import pytest
import requests
import yaml

import generate
import summarize


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("A test tried to access the network.")
    monkeypatch.setattr(requests.sessions.Session, "request", blocked)


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(generate, "ROOT", tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unit-test-credential")
    private = tmp_path / "private"
    private.mkdir()
    (private / "prompt.txt").write_bytes("Should the moon village replace bells with whistles?\r\n".encode())
    config = {"name": "pilot_01", "prompt_files": ["prompt.txt"], "prompt_version": "draft-1",
              "repetitions": 2, "settings": {"temperature": 0.5, "max_tokens": 100}, "seeds": [11, 12],
              "models": [{"label": "alpha", "id": "invented/alpha"},
                         {"label": "beta", "id": "invented/beta", "settings": {"temperature": 0.8},
                          "seeds": None, "provider": "Example"}]}
    path = private / "experiment.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("requests==2.34.2\n", encoding="utf-8")
    return path, config, tmp_path / "runs" / "pilot_01"


def response(content="  Bells!\n\nWhistles? — perhaps.\n", usage=True, finish="stop"):
    data = {"id": "fake-response", "model": "invented/version-1", "provider": "Example",
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}]}
    if usage:
        data["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.002}
    return SimpleNamespace(status_code=200, text=json.dumps(data, ensure_ascii=False), headers={"x-request-id": "fake-request"})


def mock_post(monkeypatch, returned=None):
    calls = []
    def post(url, **kwargs):
        calls.append((url, kwargs))
        return returned or response()
    monkeypatch.setattr(requests, "post", post)
    return calls


def records(run_dir):
    return sorted((run_dir / "responses").glob("*.json"))


def test_preview_is_offline_and_writes_nothing(experiment, monkeypatch, capsys):
    path, _, run_dir = experiment
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert generate.main([str(path)]) == 0
    output = capsys.readouterr().out
    assert "4 planned calls" in output
    assert "PREVIEW ONLY" in output
    assert not run_dir.parent.exists()


def test_generation_exact_inputs_outputs_and_resume(experiment, monkeypatch):
    path, _, run_dir = experiment
    returned = response()
    calls = mock_post(monkeypatch, returned)
    assert generate.main([str(path), "--run"]) == 0
    assert len(calls) == 4
    payload = calls[0][1]["json"]
    assert payload["messages"] == [{"role": "user", "content": "Should the moon village replace bells with whistles?\r\n"}]
    assert payload["seed"] == 11
    assert payload["provider"] == {"allow_fallbacks": False, "require_parameters": True}
    assert calls[2][1]["json"]["temperature"] == 0.8
    assert "seed" not in calls[2][1]["json"]
    assert calls[2][1]["json"]["provider"]["only"] == ["Example"]
    assert calls[0][1]["allow_redirects"] is False
    assert calls[0][1]["timeout"] == (15, 1800)
    saved = json.loads(records(run_dir)[0].read_text(encoding="utf-8"))
    assert saved["response_body"] == returned.text
    assert saved["format_version"] == 2
    assert saved["turn"] == 1
    assert saved["parents"] == []
    assert saved["response"] == json.loads(returned.text)
    assert saved["output_text"] == json.loads(returned.text)["choices"][0]["message"]["content"]
    snapshot = generate.read_snapshot(run_dir)
    assert snapshot["provenance"]["python_version"].startswith("3.12")
    assert snapshot["provenance"]["requirements_sha256"]
    before = {p: p.read_bytes() for p in records(run_dir)}
    assert generate.main([str(path), "--run"]) == 0
    assert len(calls) == 4
    assert before == {p: p.read_bytes() for p in records(run_dir)}
    assert "unit-test-credential" not in "".join(p.read_text(encoding="utf-8") for p in run_dir.rglob("*.json"))


@pytest.mark.parametrize("change", ["prompt", "model", "settings", "seeds", "repetitions"])
def test_changed_inputs_never_send_more_calls(experiment, monkeypatch, change):
    path, config, run_dir = experiment
    calls = mock_post(monkeypatch)
    assert generate.main([str(path), "--run"]) == 0
    if change == "prompt":
        (path.parent / "prompt.txt").write_text("A different question.", encoding="utf-8")
    else:
        if change == "model":
            config["models"][0]["id"] = "invented/changed"
        elif change == "settings":
            config["settings"]["temperature"] = 0.1
        elif change == "seeds":
            config["seeds"] = [50, 51]
        else:
            config["repetitions"] = 3
            config["seeds"] = None
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert generate.main([str(path), "--run"]) == 2
    assert len(calls) == 4


def test_interruption_holds_call_and_explicit_retry_preserves_history(experiment, monkeypatch, capsys):
    path, _, run_dir = experiment
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(requests, "post", interrupt)
    assert generate.main([str(path), "--run"]) == 130
    pending = records(run_dir)[0]
    original = pending.read_bytes()
    calls = mock_post(monkeypatch)
    assert generate.main([str(path), "--run"]) == 1
    assert len(calls) == 3
    assert pending.read_bytes() == original
    assert generate.main([str(path), "--run", "--retry", "alpha:1:1"]) == 0
    assert len(calls) == 4
    assert len(records(run_dir)) == 5
    assert pending.read_bytes() == original
    assert "may already have incurred a charge" in capsys.readouterr().out
    assert generate.main([str(path), "--run", "--retry", "alpha:1:1"]) == 2
    assert len(calls) == 4


@pytest.mark.parametrize("corruption", ["partial", "changed_content", "deleted"])
def test_corrupt_attempt_is_not_repeated(experiment, monkeypatch, corruption):
    path, _, run_dir = experiment
    calls = mock_post(monkeypatch)
    generate.main([str(path), "--run"])
    damaged = records(run_dir)[0]
    if corruption == "partial":
        damaged.write_text('{"unfinished":', encoding="utf-8")
    elif corruption == "changed_content":
        data = json.loads(damaged.read_text(encoding="utf-8"))
        data["output_text"] = "An edited result"
        damaged.write_text(json.dumps(data), encoding="utf-8")
    else:
        damaged.unlink()
    assert generate.main([str(path), "--run"]) == 1
    assert len(calls) == 4
    # The registry remembers completion even when the response file is damaged.
    assert generate.main([str(path), "--run", "--retry", "alpha:1:1"]) == 2
    assert len(calls) == 4


def test_http_failure_and_timeout_are_never_auto_retried(experiment, monkeypatch):
    path, _, run_dir = experiment
    calls = []
    def fail(url, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise requests.Timeout("unit-test-credential must not be logged")
        return SimpleNamespace(status_code=429, text='{"error":{"code":429}}', headers={})
    monkeypatch.setattr(requests, "post", fail)
    assert generate.main([str(path), "--run"]) == 1
    assert generate.main([str(path), "--run"]) == 1
    assert len(calls) == 4
    assert "unit-test-credential" not in "".join(p.read_text() for p in records(run_dir))


def test_credential_echo_is_not_saved(experiment, monkeypatch):
    path, _, run_dir = experiment
    mock_post(monkeypatch, response("unit-test-credential"))
    assert generate.main([str(path), "--run"]) == 1
    assert "unit-test-credential" not in "".join(p.read_text() for p in records(run_dir))


def test_credential_in_prompt_is_never_printed_or_saved(experiment, capsys):
    path, _, run_dir = experiment
    (path.parent / "prompt.txt").write_text("unit-test-credential", encoding="utf-8")
    assert generate.main([str(path), "--run"]) == 2
    captured = capsys.readouterr()
    assert "unit-test-credential" not in captured.out + captured.err
    assert not run_dir.exists()


def test_second_process_is_rejected(experiment, monkeypatch):
    path, _, run_dir = experiment
    calls = mock_post(monkeypatch)
    run_dir.parent.mkdir()
    with FileLock(str(run_dir) + ".lock"):
        assert generate.main([str(path), "--run"]) == 2
    assert not calls


@pytest.mark.parametrize("case", ["placeholder", "duplicate_label", "invalid_setting", "retry_without_run", "unknown_field"])
def test_invalid_configuration_is_rejected_before_payment(experiment, monkeypatch, case):
    path, config, run_dir = experiment
    calls = mock_post(monkeypatch)
    args = [str(path), "--run"]
    if case == "placeholder":
        config["models"][0]["id"] = "REPLACE_WITH_OPENROUTER_MODEL_ID"
    elif case == "duplicate_label":
        config["models"][1]["label"] = "alpha"
    elif case == "invalid_setting":
        config["settings"]["temperature"] = "hot"
    elif case == "unknown_field":
        config["api_key"] = "not-allowed"
    else:
        args = [str(path), "--retry", "alpha:1:1"]
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert generate.main(args) == 2
    assert not calls
    assert not run_dir.exists()


def test_summary_is_offline_preserves_raw_and_leaves_missing_values_blank(experiment, monkeypatch):
    path, _, run_dir = experiment
    calls = []
    def post(*args, **kwargs):
        calls.append(kwargs)
        return response(usage=len(calls) == 1, finish="length")
    monkeypatch.setattr(requests, "post", post)
    assert generate.main([str(path), "--run"]) == 0
    monkeypatch.delenv("OPENROUTER_API_KEY")
    before = {p: p.read_bytes() for p in records(run_dir)}
    assert summarize.main([str(run_dir)]) == 0
    assert len(calls) == 4
    assert before == {p: p.read_bytes() for p in records(run_dir)}
    with (run_dir / "summary" / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert rows[0]["reported_cost_usd"] == "0.002"
    assert rows[1]["prompt_tokens"] == rows[1]["reported_cost_usd"] == ""
    report = (run_dir / "summary" / "responses.md").read_text(encoding="utf-8")
    assert "  Bells!\n\nWhistles? — perhaps.\n" in report
    for filename in ("outcomes.png", "tokens.png"):
        assert (run_dir / "summary" / filename).read_bytes().startswith(b"\x89PNG")


def test_summary_includes_unresolved_and_unattempted(experiment, monkeypatch):
    path, _, run_dir = experiment
    snapshot = generate.load_config(path)
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(requests, "post", interrupt)
    assert generate.main([str(path), "--run"]) == 130
    rows, _, counts = summarize.collect(run_dir, snapshot)
    assert rows[0]["status"] == "unresolved"
    assert rows[1]["status"] == "remaining"
    assert counts["alpha"] == {"completed": 0, "failed": 0, "unresolved": 1, "blocked": 0, "remaining": 1}
    assert summarize.main([str(run_dir)]) == 0


def test_empty_or_bad_snapshot_blocks_resubmission(experiment, monkeypatch):
    path, _, run_dir = experiment
    calls = mock_post(monkeypatch)
    generate.main([str(path), "--run"])
    (run_dir / "experiment.json").write_text("{}", encoding="utf-8")
    assert generate.main([str(path), "--run"]) == 2
    assert len(calls) == 4


def test_error_responses_keep_reported_usage(experiment, monkeypatch):
    path, _, run_dir = experiment
    returned = SimpleNamespace(status_code=429, headers={}, text=json.dumps({
        "error": {"code": 429}, "provider": "Example", "usage": {"cost": 0.001}}))
    mock_post(monkeypatch, returned)
    assert generate.main([str(path), "--run"]) == 1
    rows, _, _ = summarize.collect(run_dir, generate.read_snapshot(run_dir))
    assert all(row["status"] == "failed" and row["reported_cost_usd"] == 0.001 for row in rows)


def test_private_paths_are_ignored_and_public_entrypoints_are_not():
    root = Path(__file__).resolve().parents[1]
    private_paths = ["AGENTS.md", "CONTEXT.md", ".env", ".env.local", ".envcd", "private/generated/main_01/p1.yaml",
                     "research/notes.md", "notes/draft.md", "data/source.txt", "runs/main_01--p1.lock",
                     "results/table.csv", "outputs/report.md", ".venv/pyvenv.cfg"]
    private_paths.extend(["private/prompts.csv", "private/experiment.yaml", "runs/pilot_01/experiment.json"])
    public_paths = [".env.example", "generate.py", "summarize.py", "README.md", "requirements.txt", "tests/test_workflow.py"]
    assert not subprocess.check_output(["git", "ls-files", "--", "private/", "runs/"], cwd=root)
    result = subprocess.run(["git", "check-ignore", "--no-index", "-z", "--stdin"], cwd=root,
                            input=("\0".join(private_paths + public_paths) + "\0").encode(), capture_output=True)
    assert result.returncode == 0
    assert set(result.stdout.decode().rstrip("\0").split("\0")) == set(private_paths)


@pytest.fixture
def turns(experiment):
    path, config, run_dir = experiment
    (path.parent / "second.txt").write_bytes(b"Offer a case for each village option.\r\n")
    (path.parent / "third.txt").write_text("Imagine another way to signal the moonrise.", encoding="utf-8")
    config["prompt_files"] += ["second.txt", "third.txt"]
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, config, run_dir


def test_ordered_conversations_preserve_exact_history_and_reasoning(turns, monkeypatch):
    path, _, run_dir = turns
    calls, returned_messages = [], []
    details = [{"type": "reasoning.text", "text": "  invented reasoning\n", "index": 2},
               {"type": "reasoning.encrypted", "data": "opaque-signed-data", "index": 0}]
    def post(url, **kwargs):
        # The registry and exact pending request must exist before every call.
        pending = [json.loads(p.read_text(encoding="utf-8")) for p in records(run_dir)]
        pending = [r for r in pending if r["status"] == "pending"]
        assert len(pending) == 1
        assert pending[0]["request"] == kwargs["json"]
        assert generate.read_journal(run_dir)
        calls.append(kwargs["json"])
        result = response(f"  Reply {len(calls)}.\r\n")
        data = json.loads(result.text)
        data["choices"][0]["message"]["reasoning_details"] = details
        data["usage"]["completion_tokens_details"] = {"reasoning_tokens": 2}
        returned_messages.append(data["choices"][0]["message"])
        result.text = json.dumps(data)
        return result
    monkeypatch.setattr(requests, "post", post)
    assert generate.main([str(path), "--run"]) == 0
    prompts = generate.load_config(path)["spec"]["prompts"]
    assert len(calls) == 12
    for conversation in range(4):
        start = conversation * 3
        expected = []
        for turn in range(3):
            expected.append({"role": "user", "content": prompts[turn]})
            assert calls[start + turn]["messages"] == expected
            expected.append(returned_messages[start + turn])
    saved = [json.loads(p.read_text(encoding="utf-8")) for p in records(run_dir)]
    for record in saved:
        assert len(record["parents"]) == record["turn"] - 1
        for parent in record["parents"]:
            ancestor = json.loads((run_dir / "responses" / parent["file"]).read_text(encoding="utf-8"))
            assert ancestor["record_sha256"] == parent["sha256"]
            assert ancestor["label"] == record["label"]
            assert ancestor["repetition"] == record["repetition"]
    rows, _, counts = summarize.collect(run_dir, generate.read_snapshot(run_dir))
    assert all(row["reasoning_tokens"] == 2 for row in rows)
    assert counts["alpha"]["completed"] == counts["beta"]["completed"] == 6
    before = {p: p.read_bytes() for p in run_dir.rglob("*.json")}
    assert generate.main([str(path), "--run"]) == 0
    assert len(calls) == 12
    assert before == {p: p.read_bytes() for p in run_dir.rglob("*.json")}


def test_interrupted_turn_blocks_descendants_and_retry_sends_only_named_turn(turns, monkeypatch):
    path, _, run_dir = turns
    initial = []
    def interrupt_second(url, **kwargs):
        initial.append(kwargs)
        if len(initial) == 2:
            raise KeyboardInterrupt()
        return response("First saved reply.")
    monkeypatch.setattr(requests, "post", interrupt_second)
    assert generate.main([str(path), "--run"]) == 130
    original = {p: p.read_bytes() for p in records(run_dir)}
    calls = mock_post(monkeypatch)
    assert generate.main([str(path), "--run"]) == 1
    assert len(calls) == 9  # Three unaffected conversations.
    assert generate.main([str(path), "--run", "--retry", "alpha:1:2"]) == 0
    assert len(calls) == 10  # Explicit retry does not also send turn 3.
    assert original == {p: p.read_bytes() for p in original}
    assert calls[-1][1]["json"]["messages"][1]["content"] == "First saved reply."
    assert generate.main([str(path), "--run"]) == 0
    assert len(calls) == 11
    assert len(calls[-1][1]["json"]["messages"]) == 5
    assert generate.main([str(path), "--run", "--retry", "alpha:1:2"]) == 2
    assert len(calls) == 11


@pytest.mark.parametrize("kind", ["refusal", "truncated", "empty", "whitespace", "raw_reasoning"])
def test_outcomes_and_usable_continuations(turns, monkeypatch, kind):
    path, _, run_dir = turns
    data = json.loads(response("A partial reply.", finish="length").text)
    message = data["choices"][0]["message"]
    if kind == "refusal":
        message.update(content=None, refusal="  I cannot answer this invented question.\n")
    elif kind == "empty":
        message["content"] = None
    elif kind == "whitespace":
        message["content"] = " \n"
    elif kind == "raw_reasoning":
        message["reasoning"] = "  Exact reasoning text.\n"
    returned = SimpleNamespace(status_code=200, text=json.dumps(data), headers={})
    calls = mock_post(monkeypatch, returned)
    empty = kind in {"empty", "whitespace"}
    assert generate.main([str(path), "--run"]) == (1 if empty else 0)
    assert len(calls) == (4 if empty else 12)
    rows, reports, counts = summarize.collect(run_dir, generate.read_snapshot(run_dir))
    assert counts["alpha"]["blocked"] == (4 if empty else 0)
    if not empty:
        replay = calls[1][1]["json"]["messages"][1]
        assert replay["content"] == (message.get("refusal") or message["content"])
        if kind == "raw_reasoning":
            assert replay["reasoning"] == message["reasoning"]
    assert all(json.loads(p.read_text(encoding="utf-8"))["response"] == data for p in records(run_dir))
    assert generate.main([str(path), "--run", "--retry", "alpha:1:1"]) == 2
    before = {p: p.read_bytes() for p in run_dir.rglob("*.json")}
    assert summarize.main([str(run_dir)]) == 0
    assert before == {p: p.read_bytes() for p in run_dir.rglob("*.json")}
    report = (run_dir / "summary" / "responses.md").read_text(encoding="utf-8")
    assert "4 conversations; 12 planned turns" in report
    assert report.index("## Model: alpha") < report.index("### Conversation 1") < report.index("#### Turn 1") < report.index("##### Attempt 1")
    assert "Finish reason: length" in report
    if kind == "refusal":
        assert message["refusal"] in report


def test_changed_parent_cannot_silently_change_continuation(turns, monkeypatch):
    path, _, run_dir = turns
    calls = mock_post(monkeypatch)
    assert generate.main([str(path), "--run"]) == 0
    first = records(run_dir)[0]
    data = json.loads(first.read_text(encoding="utf-8"))
    data["response"]["choices"][0]["message"]["content"] = "Changed history."
    data["output_text"] = "Changed history."
    data["record_sha256"] = generate.digest({k: v for k, v in data.items() if k != "record_sha256"})
    generate.write_json(first, data)
    # Even rewriting the registry cannot make old descendants match a new parent.
    journal = generate.read_journal(run_dir)
    journal[first.name]["sha256"] = data["record_sha256"]
    generate.write_journal(run_dir, journal)
    assert generate.main([str(path), "--run"]) == 1
    assert len(calls) == 12
    rows, _, _ = summarize.collect(run_dir, generate.read_snapshot(run_dir))
    assert rows[1]["status"] == rows[2]["status"] == "unresolved"
    assert generate.main([str(path), "--run", "--retry", "alpha:1:2"]) == 2
    assert len(calls) == 12


@pytest.mark.parametrize("change", ["reverse", "empty", "old_interface", "missing"])
def test_turn_configuration_requires_ordered_list(turns, monkeypatch, change):
    path, config, _ = turns
    calls = mock_post(monkeypatch)
    assert generate.main([str(path), "--run"]) == 0
    if change == "reverse":
        config["prompt_files"].reverse()
    elif change == "empty":
        config["prompt_files"] = []
    else:
        del config["prompt_files"]
        if change == "old_interface":
            config["prompt_file"] = "prompt.txt"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert generate.main([str(path), "--run"]) == 2
    assert len(calls) == 12


def test_multi_turn_preview_shows_unknown_history_and_writes_nothing(turns, capsys):
    path, _, run_dir = turns
    assert generate.main([str(path)]) == 0
    output = capsys.readouterr().out
    assert "4 conversations" in output
    assert "12 planned calls" in output
    assert "blocked: 8" in output
    assert "assistant reply: unknown" in output
    assert "remaining: 4" in output
    assert not run_dir.parent.exists()


@pytest.mark.parametrize("target", ["alpha:1", "alpha:1:4", "alpha:1:2"])
def test_retry_rejects_invalid_or_unattempted_turns(turns, monkeypatch, target):
    path, _, run_dir = turns
    calls = mock_post(monkeypatch)
    assert generate.main([str(path), "--run", "--retry", target]) == 2
    assert not calls
    assert not run_dir.exists()


def test_failed_turn_retry_does_not_send_other_unattempted_conversations(turns, monkeypatch):
    path, _, run_dir = turns
    count = 0
    def fail_then_interrupt(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise KeyboardInterrupt()
        return SimpleNamespace(status_code=429, text='{"error":{"code":429}}', headers={})
    monkeypatch.setattr(requests, "post", fail_then_interrupt)
    assert generate.main([str(path), "--run"]) == 130
    calls = mock_post(monkeypatch)
    assert generate.main([str(path), "--run", "--retry", "alpha:1:1"]) == 1
    assert len(calls) == 1
    assert len(records(run_dir)) == 3


def test_escaped_credential_echo_is_not_saved(experiment, monkeypatch):
    path, _, run_dir = experiment
    returned = response("unit-test-credential")
    returned.text = returned.text.replace("unit-test-credential", "unit-test-\\u0063redential")
    mock_post(monkeypatch, returned)
    assert generate.main([str(path), "--run"]) == 1
    assert "unit-test-credential" not in "".join(p.read_text() for p in records(run_dir))


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_attempt_registry_damage_stops_all_calls(experiment, monkeypatch, damage):
    path, _, run_dir = experiment
    calls = mock_post(monkeypatch)
    assert generate.main([str(path), "--run"]) == 0
    registry = run_dir / "attempts.json"
    if damage == "missing":
        registry.unlink()
    else:
        registry.write_text("{}", encoding="utf-8")
    assert generate.main([str(path), "--run"]) == 2
    assert len(calls) == 4


@pytest.mark.parametrize("boundary", ["before_pending_file", "before_final_record", "before_final_registry"])
def test_crashes_at_durable_write_boundaries_never_repeat_calls(turns, monkeypatch, boundary):
    path, _, run_dir = turns
    calls = mock_post(monkeypatch)
    original_writer = generate.write_json
    def interrupt(destination, value):
        destination = Path(destination)
        pending_file = destination.parent.name == "responses" and value.get("status") == "pending"
        final_record = destination.parent.name == "responses" and value.get("status") == "completed"
        final_registry = (destination.name == "attempts.json"
                          and any(e["status"] == "completed" for e in value.get("attempts", {}).values()))
        if {"before_pending_file": pending_file, "before_final_record": final_record,
            "before_final_registry": final_registry}[boundary]:
            raise KeyboardInterrupt()
        original_writer(destination, value)
    monkeypatch.setattr(generate, "write_json", interrupt)
    assert generate.main([str(path), "--run"]) == 130
    paid_before = len(calls)
    assert paid_before == (0 if boundary == "before_pending_file" else 1)
    monkeypatch.setattr(generate, "write_json", original_writer)
    finalized = boundary == "before_final_registry"
    assert generate.main([str(path), "--run"]) == (0 if finalized else 1)
    assert len(calls) - paid_before == (11 if finalized else 9)
    if finalized:
        assert generate.main([str(path), "--run", "--retry", "alpha:1:1"]) == 2
    else:
        before_retry = len(calls)
        assert generate.main([str(path), "--run", "--retry", "alpha:1:1"]) == 1
        assert len(calls) == before_retry + 1
        assert generate.main([str(path), "--run"]) == 0
        assert len(calls) == before_retry + 3


def test_complete_retry_selection_is_validated_before_any_call(turns, monkeypatch):
    path, _, run_dir = turns
    returned = SimpleNamespace(status_code=429, text='{"error":{"code":429}}', headers={})
    calls = mock_post(monkeypatch, returned)
    assert generate.main([str(path), "--run"]) == 1
    assert len(calls) == 4
    assert generate.main([str(path), "--run", "--retry", "alpha:1:1", "--retry", "beta:1:2"]) == 2
    assert len(calls) == 4


def test_transient_windows_file_lock_retries_only_the_save(experiment, monkeypatch):
    path, _, run_dir = experiment
    calls = mock_post(monkeypatch)
    replace = generate.os.replace
    failures = []
    def locked(source, destination):
        destination = Path(destination)
        if destination.name == "alpha__r0001__t0001__a0001.json" and destination.exists() and len(failures) < 2:
            failures.append(destination)
            raise PermissionError("Simulated transient file lock")
        return replace(source, destination)
    monkeypatch.setattr(generate.os, "replace", locked)
    assert generate.main([str(path), "--run"]) == 0
    assert len(failures) == 2
    assert len(calls) == 4
    assert len(records(run_dir)) == 4
