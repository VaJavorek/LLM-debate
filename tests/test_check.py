import pytest

import coding_check as check


def test_partitions():
    def job(uid):
        return dict(units=[dict(id=uid, user="Example")], groups={uid: "group"},
                    reference={uid: ["X"]})
    jobs = dict(test=job("1"), llm=job("2"), stability=job("2"))
    check.validate(jobs, {"0"}, {"X"})
    with pytest.raises(ValueError, match="overlap"):
        check.validate(jobs, {"1"}, {"X"})
    jobs["stability"]["units"][0]["user"] = "Changed"
    with pytest.raises(ValueError, match="repeat"):
        check.validate(jobs, {"0"}, {"X"})


def test_none_and_groups():
    from score_check import agreement

    ref = {"1": {"AA1"}, "2": {"NONE"}}
    pred = {"1": {"AA2"}, "2": {"NONE"}}
    scores = agreement(ref, pred, ["AA1", "AA2", "NONE"])
    assert scores["micro"] == scores["macro"] == scores["exact"] == 0.5
    assert scores["micro_without_none"] == 0
    assert scores["group_micro"] == 1


def test_stability_uses_first_prediction():
    from score_check import compare

    job = dict(groups={"1": "demo"}, reference={})
    first = {"1": {"frames": ["X"]}}
    rows = {"1": dict(frames=["NONE"], generation="2", usage={"cost": 0}, status="ok")}
    scores, details = compare("stability", job, rows, ["NONE", "X"], first, set())
    assert details[0]["reference"] == "X"
    assert scores["overall"]["exact"] == 0


def test_check_budget(tmp_path, monkeypatch):
    cfg = dict(common=dict(settings={"max_tokens": 40}, models={"x": ["model", "host", "Host", "fp8", 1, 1]},
                           prompts={"A": "Code"}, frames=["X", "NONE"], narratives=["N"]),
               jobs={k: dict(units=[dict(id="1", user="Example")], groups={"1": "g"}) for k in check.STAGES})
    monkeypatch.setattr(check, "OUT", tmp_path)
    monkeypatch.setattr(check.s, "dotenv_values", lambda p: {"OPENROUTER_API_KEY": "secret"})
    monkeypatch.setattr(check.s.requests, "post", lambda *a, **k: pytest.fail("unexpected call"))
    args = check.SimpleNamespace(max_usd=0, workers=1, retry=[])
    with pytest.raises(SystemExit):
        check.execute(cfg, args)
    assert not list(tmp_path.iterdir())


def test_empty_truncation(tmp_path):
    import json
    from selection import empty_length, save

    for number, content in enumerate([None, "answer"]):
        path = tmp_path / str(number)
        path.mkdir()
        choice = dict(finish_reason="length", message=dict(content=content))
        save(path / "response.json", dict(status=200, raw=json.dumps(dict(choices=[choice]))))
        assert empty_length(path) == (content is None)
