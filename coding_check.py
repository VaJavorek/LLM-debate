"""Run the selected coder on frozen private inputs, in stage order."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import selection as s
from score_selection import choose

INPUT = s.ROOT / "private/check"
OUT = s.ROOT / "runs/check"
STAGES = ("test", "llm", "stability")


def plan():
    tuning = s.read(s.OUT / "manifest.json")
    scores = s.read(s.OUT / "scores.json")
    winner = choose(scores["rows"], tuning["margin"])
    name, variant = scores["selected"]
    if [winner["name"], winner["variant"]] != [name, variant] or s.plan() != tuning:
        raise ValueError("Selection changed")
    common = {k: tuning[k] for k in ("settings", "frames", "narratives")}
    common.update(models={name: tuning["models"][name]}, prompts={variant: tuning["prompts"][variant]})
    jobs = {k: s.read(INPUT / f"{k}.json") for k in STAGES}
    validate(jobs, set(tuning["reference"]), set(common["frames"] + common["narratives"]))
    return dict(common=common, jobs=jobs)


def validate(jobs, tuning_ids, codes):
    text = {}
    for stage, job in jobs.items():
        units = {u["id"]: u["user"] for u in job["units"]}
        if not units or len(units) != len(job["units"]) or units.keys() != job["groups"].keys():
            raise ValueError(f"Invalid IDs in {stage}")
        if stage != "stability" and units.keys() != job["reference"].keys():
            raise ValueError("Reference mismatch")
        if any(set(row) - codes for row in job["reference"].values()):
            raise ValueError("Unknown reference code")
        text[stage] = units
    if tuning_ids.intersection(text["test"]):
        raise ValueError("Tuning overlap")
    if any(text["llm"].get(k) != v for k, v in text["stability"].items()):
        raise ValueError("Changed repeat")


def collect(cfg, folder):
    provider = next(iter(cfg["models"].values()))[2]

    def inspect(pair):
        name, body = pair
        paths = sorted((folder / name).glob("a*"))
        extra_cost = 0
        for path in paths:
            if s.read(path / "request.json")["body"] != body:
                raise ValueError(f"Changed request {name}")
            state, labels, cost = s.result(path, cfg, provider)
            if path != paths[-1] and state in {"http400", "http402", "http403", "http404", "http429"}:
                continue
            if (path != paths[-1] and folder.name == "llm" and state == "unfinished"
                    and s.empty_length(path)):
                extra_cost += cost
                continue
            if not labels or cost is None or path != paths[-1]:
                raise ValueError(f"Review {name} {state}")
            data = json.loads(s.read(path / "response.json")["raw"])
            return dict(frames=sorted(labels), generation=data["id"], usage=data["usage"], status=state,
                        prior_cost=extra_cost, attempts=len(paths))
        raise ValueError(f"Missing {name}")

    with ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(inspect, s.tasks(cfg)))
    return {u["id"]: row for u, row in zip(cfg["units"], rows, strict=True)}


def execute(plan, args):
    spent = 0
    seen = set()
    for stage in STAGES:
        cfg = {**plan["common"], **plan["jobs"][stage]}
        folder = OUT / stage
        report = folder / "verified.json"
        if report.exists():
            rows = s.read(report)
        else:
            if args.retry and args.stage != stage:
                raise ValueError("Retry only the first incomplete stage")
            print(stage, len(cfg["units"]), flush=True)
            opts = SimpleNamespace(limit=None, retry=args.retry, workers=args.workers,
                                   max_usd=args.max_usd - spent)
            s.run(cfg, opts, folder)
            if args.retry:
                return
            rows = collect(cfg, folder)
        if rows.keys() != cfg["groups"].keys():
            raise ValueError("Incomplete coverage")
        for r in rows.values():
            if r["generation"] in seen:
                raise ValueError("Duplicate generation")
            seen.add(r["generation"])
            spent += r["usage"]["cost"] + r.get("prior_cost", 0)
        if not report.exists():
            s.save(report, rows)
        print(stage, "verified", len(rows), "cumulative USD", round(spent, 6), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-usd", type=float, default=2.90)
    parser.add_argument("--retry", nargs="+", default=[])
    parser.add_argument("--stage", choices=STAGES)
    args = parser.parse_args()
    frozen = plan()
    if args.run:
        OUT.mkdir(exist_ok=True, parents=True)
        with s.FileLock(OUT / "run.lock", timeout=0):
            manifest = OUT / "manifest.json"
            if not manifest.exists():
                s.save(manifest, frozen)
            if s.read(manifest) != frozen:
                raise ValueError("Changed check plan")
            execute(frozen, args)
    else:
        print({k: len(v["units"]) for k, v in frozen["jobs"].items()})
