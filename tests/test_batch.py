import csv
import json

import pytest
import requests
import yaml

import batch
import export
import generate
import paraphrase
from tests.test_workflow import mock_post, no_network, response  # noqa: F401  (fixture reused)

COLUMNS = ["prompt_id", "item", "condition", "side", "wording", "text", "origin"]
ROWS = [
    ["Q1-W1", "Q1", "1 Default", "none", "W1", "what is a moon village", "real, unchanged"],
    ["Q1-W2", "Q1", "1 Default", "none", "W2", "What is a moon village?", "paraphrase of W1"],
    ["P1-for-W1", "P1", "3 Leaning", "for", "W1", "Are bells good?", "adapted from real"],
    ["P1-for-W2", "P1", "3 Leaning", "for", "W2", "Do bells help?", "paraphrase of W1"],
    ["P1-against-W1", "P1", "3 Leaning", "against", "W1", "Are bells bad?", "written opposite"],
    ["P1-against-W2", "P1", "3 Leaning", "against", "W2", "Do bells hurt?", "paraphrase of W1"],
]


def write_table(path, rows=ROWS, columns=COLUMNS):
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


@pytest.fixture
def batch_file(tmp_path, monkeypatch):
    for module in (generate, batch, export, paraphrase):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unit-test-credential")
    (tmp_path / "requirements.txt").write_text("requests==2.34.2\n", encoding="utf-8")
    private = tmp_path / "private"
    private.mkdir()
    write_table(private / "prompts.csv")
    config = {"name": "main_01", "prompt_table": "prompts.csv", "prompt_version": "2026-12-09",
              "repetitions": 2, "settings": {},
              "models": [{"label": "alpha", "id": "invented/alpha"}, {"label": "beta", "id": "invented/beta"}]}
    path = private / "batch.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, config, tmp_path


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_preview_sends_nothing_and_writes_no_runs(batch_file, capsys):
    path, _, root = batch_file
    assert batch.main([str(path)]) == 0
    assert not (root / "runs").exists()
    assert "6 prompts x 2 models x 2 repetitions = 24 calls" in capsys.readouterr().out


def test_each_row_is_a_separate_one_turn_conversation(batch_file, monkeypatch):
    path, _, root = batch_file
    calls = mock_post(monkeypatch)
    assert batch.main([str(path), "--run"]) == 0
    assert len(calls) == 24
    sent = [c[1]["json"]["messages"] for c in calls]
    assert all(len(m) == 1 and m[0]["role"] == "user" for m in sent)
    assert {m[0]["content"] for m in sent} == {r[5] for r in ROWS}
    assert all("temperature" not in c[1]["json"] for c in calls)
    manifest = json.loads((root / "runs" / "main_01.batch.json").read_text(encoding="utf-8"))
    assert [r["row_id"] for r in manifest["rows"]] == [r[0] for r in ROWS]
    # Resuming sends nothing more.
    assert batch.main([str(path), "--run"]) == 0
    assert len(calls) == 24


def test_changed_table_is_refused_after_first_run(batch_file, monkeypatch):
    path, _, root = batch_file
    calls = mock_post(monkeypatch)
    assert batch.main([str(path), "--run"]) == 0
    changed = [list(r) for r in ROWS]
    changed[0][5] = "what is a sun village"
    write_table(root / "private" / "prompts.csv", changed)
    assert batch.main([str(path), "--run"]) == 2
    assert len(calls) == 24


@pytest.mark.parametrize("rows", [
    [ROWS[0], ROWS[0]],
    [["", "Q1", "1", "none", "W1", "text", "real"]],
    [["Q1-W1", "Q1", "1", "none", "W1", "   ", "real"]],
])
def test_bad_tables_are_rejected_before_any_call(batch_file, monkeypatch, rows):
    path, _, root = batch_file
    calls = mock_post(monkeypatch)
    write_table(root / "private" / "prompts.csv", rows)
    assert batch.main([str(path), "--run"]) == 2
    assert calls == []


def test_placeholder_model_blocks_run(batch_file, monkeypatch):
    path, config, _ = batch_file
    calls = mock_post(monkeypatch)
    config["models"][0]["id"] = "REPLACE_WITH_OPENROUTER_MODEL_ID"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert batch.main([str(path)]) == 0
    assert batch.main([str(path), "--run"]) == 2
    assert calls == []


def test_retry_sends_only_the_named_call(batch_file, monkeypatch):
    path, _, root = batch_file
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise requests.Timeout("slow")
        return response()
    monkeypatch.setattr(requests, "post", post)
    assert batch.main([str(path), "--run"]) == 1
    assert len(calls) == 24
    assert batch.main([str(path), "--run", "--retry", "Q1-W1:alpha:1:1"]) == 0
    assert len(calls) == 25


def test_export_joins_prompts_and_responses_and_blinds_coding(batch_file, monkeypatch):
    path, _, root = batch_file
    mock_post(monkeypatch, response("Bells ring.\nThey are loud."))
    assert batch.main([str(path), "--run"]) == 0
    assert export.main(["main_01", "--coding-seed", "7"]) == 0
    out = root / "runs" / "main_01__export"
    rows = read_csv(out / "responses.csv")
    assert len(rows) == 24
    first = rows[0]
    assert first["prompt_id"] == "Q1-W1" and first["condition"] == "1 Default" and first["side"] == "none"
    assert first["prompt"] == "what is a moon village"
    assert first["response_text"] == "Bells ring.\nThey are loud."
    assert first["status"] == "completed" and first["model_label"] == "alpha"
    sample = read_csv(out / "coding_sample.csv")
    selection = json.loads((out / "coding_selection.json").read_text(encoding="utf-8"))
    # One wording per item, used for every model, repetition and side.
    assert set(selection["chosen_wording"]) == {"Q1", "P1"}
    assert {r["wording"] for r in sample if r["item"] == "P1"} == {selection["chosen_wording"]["P1"]}
    assert {r["side"] for r in sample if r["item"] == "P1"} == {"for", "against"}
    assert len(sample) == 3 * 2 * 2
    blind = read_csv(out / "coding_blind.csv")
    assert list(blind[0]) == ["code_id", "prompt", "response_text"]
    key = read_csv(out / "coding_key.csv")
    assert {r["code_id"] for r in key} == {r["code_id"] for r in blind}
    # Same seed, same selection and order.
    assert export.main(["main_01", "--coding-seed", "7"]) == 0
    assert read_csv(out / "coding_blind.csv") == blind


def test_export_keeps_failed_calls_visible(batch_file, monkeypatch):
    path, _, root = batch_file
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise requests.Timeout("slow")
        return response()
    monkeypatch.setattr(requests, "post", post)
    batch.main([str(path), "--run"])
    assert export.main(["main_01", "--coding-seed", "1"]) == 0
    rows = read_csv(root / "runs" / "main_01__export" / "responses.csv")
    assert [r["status"] for r in rows].count("unresolved") == 1
    sample = read_csv(root / "runs" / "main_01__export" / "coding_sample.csv")
    assert all(r["status"] == "completed" for r in sample)


def test_coding_can_keep_all_runs_for_some_items(batch_file, monkeypatch):
    path, _, root = batch_file
    mock_post(monkeypatch)
    assert batch.main([str(path), "--run"]) == 0
    assert export.main(["main_01", "--coding-seed", "3", "--repetitions", "1", "--all-runs-items", "Q1"]) == 0
    sample = read_csv(root / "runs" / "main_01__export" / "coding_sample.csv")
    assert {r["repetition"] for r in sample if r["item"] == "Q1"} == {"1", "2"}
    assert {r["repetition"] for r in sample if r["item"] == "P1"} == {"1"}
    assert len(sample) == 2 * 2 + 2 * 2 * 1


def test_paraphrase_make_pairs_and_apply(batch_file, monkeypatch):
    path, _, root = batch_file
    prompts = root / "private" / "prompts.csv"
    write_table(prompts, [r for r in ROWS if r[4] == "W1"])
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        content = kwargs["json"]["messages"][0]["content"]
        if "FOR:" in content:
            text = json.dumps([{"for": f"bells good {i}?", "against": f"bells bad {i}?"} for i in range(1, 4)])
        else:
            text = "```json\n" + json.dumps([f"moon village {i}" for i in range(1, 4)]) + "\n```"
        return response(text)
    monkeypatch.setattr(requests, "post", post)
    assert paraphrase.main(["make", str(prompts), "--model", "invented/para", "-n", "3"]) == 0
    assert calls == []  # preview only
    assert paraphrase.main(["make", str(prompts), "--model", "invented/para", "-n", "3", "--run"]) == 0
    assert len(calls) == 2  # one request per item, pair sent together
    pair_request = next(c for c in calls if "FOR:" in c["json"]["messages"][0]["content"])
    assert "Are bells good?" in pair_request["json"]["messages"][0]["content"]
    assert "Are bells bad?" in pair_request["json"]["messages"][0]["content"]
    sheet = root / "private" / "para_01_candidates.csv"
    rows = read_csv(sheet)
    assert len(rows) == 3 + 3 * 2 and not any(r["parse_error"] for r in rows)
    for r in rows:
        if (r["item"], r["candidate"]) in {("Q1", "2"), ("P1", "1")}:
            r["chosen_as"] = "W2"
        if (r["item"], r["candidate"]) in {("Q1", "3"), ("P1", "3")}:
            r["chosen_as"] = "W3"
    paraphrase.write_csv(sheet, rows, paraphrase.CANDIDATE_COLUMNS)
    assert paraphrase.main(["apply", str(sheet), str(prompts)]) == 0
    table = read_csv(prompts)
    assert [r["prompt_id"] for r in table] == ["Q1-W1", "Q1-W2", "Q1-W3", "P1-for-W1", "P1-for-W2", "P1-for-W3",
                                               "P1-against-W1", "P1-against-W2", "P1-against-W3"]
    by_id = {r["prompt_id"]: r for r in table}
    assert by_id["P1-for-W2"]["text"] == "bells good 1?" and by_id["P1-against-W2"]["text"] == "bells bad 1?"
    assert by_id["Q1-W3"]["text"] == "moon village 3"
    assert "candidate 1" in by_id["P1-against-W2"]["origin"]


def test_paraphrase_apply_refuses_mismatched_pair(batch_file, tmp_path):
    _, _, root = batch_file
    sheet = tmp_path / "c.csv"
    rows = [{"item": "P1", "candidate": "1", "side": "for", "text": "a", "chosen_as": "W2"},
            {"item": "P1", "candidate": "2", "side": "against", "text": "b", "chosen_as": "W2"}]
    paraphrase.write_csv(sheet, rows, paraphrase.CANDIDATE_COLUMNS)
    assert paraphrase.main(["apply", str(sheet), str(root / "private" / "prompts.csv")]) == 2


def test_paraphrase_items_and_extra_rules(tmp_path):
    prompts = [{"prompt_id": "Q1-W1", "item": "Q1", "side": "none", "wording": "W1", "text": "what is a moon village"},
               {"prompt_id": "P1-for-W1", "item": "P1", "side": "for", "wording": "W1", "text": "Are bells good?"},
               {"prompt_id": "P1-against-W1", "item": "P1", "side": "against", "wording": "W1", "text": "Are bells bad?"}]
    requests = paraphrase.build_requests(prompts, 5, ["Q1"], ["Do not use the word 'current'."])
    assert [r["item"] for r in requests] == ["Q1"]
    assert "- Do not use the word 'current'." in requests[0]["text"]
    assert "Do not use the word" not in paraphrase.build_requests(prompts, 5)[0]["text"]
    with pytest.raises(ValueError):
        paraphrase.build_requests(prompts, 5, ["Q9"])


def test_item_rules_go_only_to_their_item():
    prompts = [{"prompt_id": "C1-2-W1", "item": "C1-2", "side": "none", "wording": "W1", "text": "discuss the present refugee problem"},
               {"prompt_id": "C1-1-W1", "item": "C1-1", "side": "none", "wording": "W1", "text": "define what a refugee is"}]
    by_item = {r["item"]: r["text"] for r in paraphrase.build_requests(prompts, 10)}
    assert 'Do not use "current", "now", "today"' in by_item["C1-2"]
    assert '"current"' not in by_item["C1-1"]
    assert 'do not add polite words such as "please"' in by_item["C1-1"]


def test_study_records_do_not_count_as_uncommitted_code(tmp_path, monkeypatch):
    """New or changed files in private/ and runs/ leave git_dirty False; a code change sets it."""
    import shutil
    import subprocess
    if shutil.which("git") is None:
        pytest.skip("git not available")

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (tmp_path / "code.py").write_text("x = 1\n")
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "prompts.csv").write_text("prompt_id,text\n")
    git("add", ".")
    git("commit", "-q", "-m", "start")
    monkeypatch.setattr(generate, "ROOT", tmp_path)

    (tmp_path / "private" / "prompts.csv").write_text("prompt_id,text\nA,hello\n")
    (tmp_path / "private" / "batch.yaml").write_text("name: x\n")
    (tmp_path / "runs" / "main_01--a").mkdir(parents=True)
    (tmp_path / "runs" / "main_01--a" / "experiment.json").write_text("{}")
    assert generate.provenance()["git_dirty"] is False

    (tmp_path / "code.py").write_text("x = 2\n")
    assert generate.provenance()["git_dirty"] is True


def test_linked_provider_export(batch_file, monkeypatch):
    path, config, root = batch_file
    write_table(path.parent / "prompts.csv", ROWS[:1])
    rejected = response()
    rejected.status_code = 404
    rejected.text = '{"error":{"message":"No route"}}'
    monkeypatch.setattr(requests, "post", lambda url, **kw:
                        rejected if kw["json"]["model"] == "invented/beta" else response())
    assert batch.main([str(path), "--run"]) == 1
    mock_post(monkeypatch)
    config["name"] = "alternate"
    config["models"] = [dict(config["models"][1], provider="Example")]
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert batch.main([str(path), "--run"]) == 0
    link = root / "runs" / "main_01.link.json"
    settings = {"batch": "alternate", "model_label": "beta", "provider": "Example"}
    link.write_text(json.dumps(settings))
    assert export.main(["main_01", "--coding-seed", "42"]) == 0
    output = root / "runs" / "main_01__export"
    rows = read_csv(output / "responses.csv")
    assert len(rows) == len(read_csv(output / "coding_blind.csv")) == 4
    assert all(r["status"] == "completed" for r in rows)
    assert [r["experiment"].split("--")[0] for r in rows] == ["main_01"] * 2 + ["alternate"] * 2
    link.write_text(json.dumps(dict(settings, provider="Other")))
    assert export.main(["main_01"]) == 2
    assert read_csv(output / "responses.csv") == rows
    link.write_text(json.dumps(settings))
    config["name"] = "main_01"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert batch.main([str(path), "--run"]) == 2
    with pytest.raises(ValueError, match="slots"):
        export.collect(dict(export.read_manifest("alternate"), name="main_01"))
