"""Offline frame agreement reports for verified coding stages."""
import csv
from statistics import mean

import coding_check as check
from score_selection import metrics
from selection import read


def agreement(ref, pred, labels):
    def group(values):
        return {k: {v[:2] if v != "NONE" else v for v in codes} for k, codes in values.items()}

    result = metrics(ref, pred, labels)
    groups = metrics(group(ref), group(pred), sorted({l[:2] if l != "NONE" else l for l in labels}))
    result.update(group_micro=groups["micro"], group_macro=groups["macro"])
    stats = [v for k, v in result["labels"].items() if k != "NONE"]
    total = sum(v["support"] + v["predicted"] for v in stats)
    result["micro_without_none"] = 2 * sum(v["tp"] for v in stats) / total if total else None
    result["mean_reference_frames"] = sum(v["support"] for v in stats) / len(ref)
    result["mean_predicted_frames"] = sum(v["predicted"] for v in stats) / len(ref)
    return result


def compare(stage, job, rows, labels, first, excluded):
    pred = {k: set(r["frames"]) for k, r in rows.items()}
    if pred.keys() != job["groups"].keys():
        raise ValueError("Incomplete coverage")
    if stage == "stability":
        ref = {k: set(first[k]["frames"]) for k in pred}
    else:
        ref = {k: set(v) & set(labels) or {"NONE"} for k, v in job["reference"].items()}
    groups = job["groups"]
    subsets = {"overall": list(pred)}
    for g in sorted(set(groups.values())):
        subsets[g] = [k for k in pred if groups[k] == g]
    if excluded:
        subsets["without_example_context"] = [k for k in pred if k not in excluded]
    scores = {name: agreement({k: ref[k] for k in keys}, {k: pred[k] for k in keys}, labels)
              for name, keys in subsets.items()}
    units = [dict(stage=stage, unit=k, source=groups[k], reference=" ".join(sorted(ref[k])),
                  predicted=" ".join(sorted(pred[k])), exact=ref[k] == pred[k],
                  example_context=k in excluded, status=rows[k]["status"],
                  generation=rows[k]["generation"], attempts=rows[k].get("attempts", 1),
                  cost=rows[k]["usage"]["cost"] + rows[k].get("prior_cost", 0)) for k in pred]
    return scores, units


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(folder, plan, verified):
    common = plan["common"]
    labels = common["frames"]
    system = next(iter(common["prompts"].values()))
    previous = {line.strip().removeprefix("Sentence before: ") for line in system.splitlines()
                if line.strip().startswith("Sentence before: ")}
    summary, per_label, units = [], [], []
    for stage, rows in verified.items():
        job = plan["jobs"][stage]
        excluded = {u["id"] for u in job["units"] if stage == "test" and
                    u["user"].rsplit("Code only the marked unit: ", 1)[-1] in previous}
        scores, details = compare(stage, job, rows, labels, verified.get("llm"), excluded)
        units.extend(details)
        for group, values in scores.items():
            for code, stats in values.pop("labels").items():
                per_label.append(dict(stage=stage, source=group, frame=code, **stats))
            summary.append(dict(stage=stage, source=group, **values))
        print(stage, "USD", round(sum(u["cost"] for u in details), 6),
              "narrative issues", sum(u["status"] != "ok" for u in details))
        if stage == "llm":
            print("Equal model mean micro-F1", mean(v["micro"] for g, v in scores.items() if g != "overall"))
    write_csv(folder / "summary.csv", summary)
    write_csv(folder / "frames.csv", per_label)
    write_csv(folder / "units.csv", units)


if __name__ == "__main__":
    plan = check.plan()
    if plan != read(check.OUT / "manifest.json"):
        raise ValueError("Changed inputs")
    verified = {}
    seen = set()
    for stage in check.STAGES:
        folder = check.OUT / stage
        rows = read(folder / "verified.json")
        for record in rows.values():
            if record["generation"] in seen:
                raise ValueError("Duplicate generation")
            seen.add(record["generation"])
        verified[stage] = rows
    report(check.OUT, plan, verified)
