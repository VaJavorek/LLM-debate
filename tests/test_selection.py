import json
from types import SimpleNamespace

import pytest

import selection as s


def test_resume(tmp_path, monkeypatch):
    cfg = dict(units=[dict(id="1", user="Example")], prompts={"A": "Code"},
               settings={"max_tokens": 40}, models={"x": ["model", "host", "Host", "fp8", 1, 1]},
               frames=["X", "NONE"], narratives=["N"])
    args = SimpleNamespace(limit=None, max_usd=1, retry=[], workers=1)
    monkeypatch.setattr(s, "OUT", tmp_path)
    monkeypatch.setattr(s, "dotenv_values", lambda p: {"OPENROUTER_API_KEY": "secret"})
    calls = []

    def post(url, **kw):
        calls.append(kw["json"])
        assert (tmp_path / "x_A_0000/a001/request.json").exists()
        content = json.dumps(dict(frames=["X"], narrative="N"))
        choice = dict(finish_reason="stop", message=dict(content=content))
        return SimpleNamespace(status_code=200, text=json.dumps(
            dict(model="model", provider="Host", choices=[choice], usage=dict(cost=0.01))))

    monkeypatch.setattr(s.requests, "post", post)
    s.run(cfg, args)
    s.run(cfg, args)
    assert len(calls) == 1
    args.retry = ["x_A_0000"]
    with pytest.raises(ValueError):
        s.run(cfg, args)
    assert "secret" not in (tmp_path / "x_A_0000/a001/request.json").read_text()


def test_scoring_and_selection():
    from score_selection import metrics, choose

    ref = {"1": {"A", "B"}, "2": {"NONE"}}
    labels = ["A", "B", "C", "NONE"]
    with pytest.raises(ValueError):
        metrics(ref, {"1": {"A"}}, labels)
    scores = metrics(ref, {"1": {"A", "C"}, "2": {"NONE"}}, labels)
    assert scores["micro"] == scores["macro"] == 2 / 3
    assert scores["exact"] == 0.5
    rows = [dict(name="first", micro=.8, length=10, cost=2),
            dict(name="second", micro=.795, length=20, cost=1),
            dict(name="second", micro=.79, length=12, cost=1),
            dict(name="first", micro=.75, length=20, cost=2)]
    assert choose(rows, .01) == rows[2]
    assert choose(rows, .004) == rows[0]


def test_timeout_never_resubmits(tmp_path, monkeypatch):
    cfg = dict(units=[dict(id="1", user="Example")], prompts={"A": "Code"},
               settings={"max_tokens": 40}, models={"x": ["model", "host", "Host", "fp8", 1, 1]})
    args = SimpleNamespace(limit=None, max_usd=1, retry=[], workers=1)
    monkeypatch.setattr(s, "OUT", tmp_path)
    monkeypatch.setattr(s, "dotenv_values", lambda p: {"OPENROUTER_API_KEY": "secret"})

    def timeout(*args, **kwargs):
        raise s.requests.Timeout()

    monkeypatch.setattr(s.requests, "post", timeout)
    with pytest.raises(SystemExit):
        s.run(cfg, args)
    with pytest.raises(ValueError, match="unresolved"):
        s.run(cfg, args)
