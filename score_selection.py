"""Offline evaluation of a complete tuning run."""
import json
from statistics import mean

import selection as s


def metrics(truth, predicted, labels):
    if not truth or truth.keys() != predicted.keys():
        raise ValueError("Incomplete coverage")
    per_label = {}
    hits = total = count = 0
    for label in labels:
        actual = {k for k, values in truth.items() if label in values}
        found = {k for k, values in predicted.items() if label in values}
        tp = len(actual & found)
        hits += tp
        total += len(actual)
        count += len(found)
        per_label[label] = dict(support=len(actual), predicted=len(found), tp=tp,
                                f1=2 * tp / (len(actual) + len(found)) if actual else None)
    return dict(n=len(truth), precision=hits / count, recall=hits / total,
                micro=2 * hits / (count + total),
                macro=mean(x["f1"] for x in per_label.values() if x["support"]),
                exact=mean(truth[k] == predicted[k] for k in truth), labels=per_label)


def choose(rows, margin):
    best = max(r["micro"] for r in rows)
    # Compare model costs over the same balanced mix of prompts.
    costs = {r["name"]: sum(t["cost"] for t in rows if t["name"] == r["name"]) for r in rows}
    return min((r for r in rows if r["micro"] >= best - margin - 1e-12),
               key=lambda r: (costs[r["name"]], r["length"], -r["micro"]))


def evaluate(cfg):
    gold = {k: set(v) & set(cfg["frames"]) or {"NONE"} for k, v in cfg["reference"].items()}
    buckets = {}
    seen = set()
    for name, body in s.tasks(cfg):
        model, variant, i = name.split("_")
        uid = cfg["units"][int(i)]["id"]
        row = buckets.setdefault((model, variant), dict(
            name=model, variant=variant, length=len(cfg["prompts"][variant]),
            cost=0, input=0, output=0, narrative_errors=0, predictions={}))
        attempts = sorted((s.OUT / name).glob("a*"))
        if not attempts:
            raise ValueError(f"Missing {name}")
        for path in attempts:
            if s.read(path / "request.json")["body"] != body:
                raise ValueError(f"Changed request {name}")
            state, labels, cost = s.result(path, cfg, cfg["models"][model][2])
            if cost is None or uid in row["predictions"]:
                raise ValueError(f"Unresolved or duplicate {name}")
            row["cost"] += cost
            if labels is None:
                continue
            data = json.loads(s.read(path / "response.json")["raw"])
            if data["model"] != body["model"] or data["id"] in seen:
                raise ValueError(f"Unexpected model or duplicate generation {name}")
            seen.add(data["id"])
            row["predictions"][uid] = labels
            row["input"] += data["usage"]["prompt_tokens"]
            row["output"] += data["usage"]["completion_tokens"]
            row["narrative_errors"] += int(state == "narrative")
    rows = list(buckets.values())
    for row in rows:
        pred = row.pop("predictions")
        row.update(metrics(gold, pred, cfg["frames"]))
        row["predictions"] = {k: sorted(v) for k, v in pred.items()}
    winner = choose(rows, cfg["margin"])
    return dict(rows=rows, selected=[winner["name"], winner["variant"]], margin=cfg["margin"])


if __name__ == "__main__":
    config = s.plan()
    if s.read(s.OUT / "manifest.json") != config:
        raise ValueError("Changed inputs")
    report = evaluate(config)
    for r in report["rows"]:
        print(r["name"], r["variant"], {k: round(r[k], 6) for k in
              ("n", "precision", "recall", "micro", "macro", "exact", "cost", "narrative_errors", "output")})
    print("Selected", report["selected"])
    target = s.OUT / "scores.json"
    if not target.exists():
        s.save(target, report)
    elif s.read(target) != report:
        raise ValueError("Saved scores differ")
