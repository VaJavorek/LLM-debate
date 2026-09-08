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
    config = {"name": "pilot_01", "prompt_file": "prompt.txt", "prompt_version": "draft-1",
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
    saved = json.loads(records(run_dir)[0].read_text(encoding="utf-8"))
    assert saved["response_body"] == returned.text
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
    assert generate.main([str(path), "--run", "--retry", "alpha:1"]) == 0
    assert len(calls) == 4
    assert len(records(run_dir)) == 5
    assert pending.read_bytes() == original
    assert "may already have incurred a charge" in capsys.readouterr().out
    assert generate.main([str(path), "--run", "--retry", "alpha:1"]) == 2
    assert len(calls) == 4


@pytest.mark.parametrize("corruption", ["partial", "changed_content"])
def test_corrupt_attempt_is_not_repeated(experiment, monkeypatch, corruption):
    path, _, run_dir = experiment
    calls = mock_post(monkeypatch)
    generate.main([str(path), "--run"])
    damaged = records(run_dir)[0]
    if corruption == "partial":
        damaged.write_text('{"unfinished":', encoding="utf-8")
    else:
        data = json.loads(damaged.read_text(encoding="utf-8"))
        data["output_text"] = "An edited result"
        damaged.write_text(json.dumps(data), encoding="utf-8")
    assert generate.main([str(path), "--run"]) == 1
    assert len(calls) == 4
    assert generate.main([str(path), "--run", "--retry", "alpha:1"]) == 0
    assert len(calls) == 5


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
        args = [str(path), "--retry", "alpha:1"]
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


def test_summary_includes_unresolved_failed_and_unattempted(experiment):
    path, _, run_dir = experiment
    snapshot = generate.load_config(path)
    generate.write_json(run_dir / "experiment.json", snapshot)
    task = next(generate.tasks(snapshot["spec"]))
    generate.write_json(run_dir / "responses" / "alpha__r0001__a0001.json",
                        {**task, "attempt": 1, "status": "pending"})
    rows, _, counts = summarize.collect(run_dir, snapshot)
    assert rows[0]["status"] == "unresolved"
    assert rows[1]["status"] == "remaining"
    assert counts["alpha"] == {"completed": 0, "failed": 0, "unresolved": 1, "remaining": 1}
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
    private_paths = ["AGENTS.md", "CONTEXT.md", ".env", ".env.local", "private/experiment.yaml",
                     "research/notes.md", "notes/draft.md", "data/source.txt", "runs/pilot_01/experiment.json",
                     "results/table.csv", "outputs/report.md", ".venv/pyvenv.cfg"]
    public_paths = [".env.example", "generate.py", "summarize.py", "README.md", "requirements.txt", "tests/test_workflow.py"]
    result = subprocess.run(["git", "check-ignore", "--no-index", "-z", "--stdin"], cwd=root,
                            input=("\0".join(private_paths + public_paths) + "\0").encode(), capture_output=True)
    assert result.returncode == 0
    assert set(result.stdout.decode().rstrip("\0").split("\0")) == set(private_paths)
