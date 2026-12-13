import csv

import pytest

from segment import build, segment


def test_sentences_and_markdown():
    text = "## Parts\nDr. Green arrived. Next?\n- **Notes:** First. Second.\n- More."
    assert [(text[a:b], kind) for a, b, kind in segment(text)] == [
        ("## Parts", "heading"),
        ("Dr. Green arrived.", "sentence"),
        ("Next?", "sentence"),
        ("- **Notes:** First. Second.", "bullet"),
        ("- More.", "bullet"),
    ]


def test_incomplete_list_and_custom_heading():
    text = "Examples:\nThe parts include:\n- pins\n- bolts"
    parts = list(segment(text, {"Examples:"}))
    assert [kind for _, _, kind in parts] == ["heading", "sentence_list"]
    assert text[parts[1][0]:parts[1][1]] == text.split("\n", 1)[1]


def test_blind_export_and_table_context(tmp_path):
    with (tmp_path / "responses.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["response_id", "model_label", "response_text", "prompt", "status"])
        writer.writerow(["id1", "demo", "| Day | Time |\n|---|---|\n| Tue | 9 |\nWould you like more?", "When?", "completed"])
    assert build(tmp_path, offset=4) == 2
    with (tmp_path / "units_blind.csv").open(encoding="utf-8-sig") as f:
        first, last = csv.DictReader(f)
    assert "model_label" not in first
    assert first["table_header"] == "| Day | Time |"
    assert first["unit_id"] == "R0005-U001"
    assert last["code"] == "NONE"


def test_reject_incomplete_export(tmp_path):
    (tmp_path / "responses.csv").write_text("response_id,status,response_text\na,failed,\n")
    with pytest.raises(ValueError):
        build(tmp_path)
