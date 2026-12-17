"""Compare fixed coding prompts on a private tuning split only."""
import argparse
import json
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import dotenv_values
from filelock import FileLock

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "private/selection"
OUT = ROOT / "runs/selection"
API = "https://openrouter.ai/api/v1"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    with path.open("x", encoding="utf8") as file:
        json.dump(data, file, ensure_ascii=False)


def now():
    return datetime.now(timezone.utc).isoformat()


def plan():
    config = read(INPUT / "tuning.json")
    prompts = {v: (INPUT / f"{v}.txt").read_text(encoding="utf8") for v in config["variants"]}
    ids = [row["id"] for row in config["units"]]
    if not ids or len(set(ids)) != len(ids) or set(ids) != config["reference"].keys():
        raise ValueError("Invalid tuning IDs")
    return dict(config, prompts=prompts)


def tasks(cfg):
    for i, unit in enumerate(cfg["units"]):
        for v, prompt in cfg["prompts"].items():
            for name, (model, tag, provider, precision, pin, pout) in cfg["models"].items():
                body = dict(cfg["settings"], model=model, messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": unit["user"]}],
                    provider=dict(order=[tag], allow_fallbacks=False, require_parameters=True,
                                  quantizations=[precision], max_price=dict(prompt=pin, completion=pout)))
                yield f"{name}_{v}_{i:04}", body


def submit(key, path, body):
    save(path / "request.json", dict(start=now(), body=body))
    try:
        r = requests.post(API + "/chat/completions", json=body, timeout=(15, 300),
                          allow_redirects=False, headers={"Authorization": "Bearer " + key})
    except requests.RequestException as exc:
        save(path / "unknown.json", dict(end=now(), error=type(exc).__name__))
        return
    save(path / "response.json", dict(end=now(), status=r.status_code, raw=r.text))


def result(path, cfg, provider):
    if not (path / "response.json").exists():
        return "unknown", None, None
    record = read(path / "response.json")
    status = record["status"]
    if status != 200:
        return f"http{status}", None, 0 if status in (400, 402, 403, 404, 429) else None
    cost = None
    try:
        data = json.loads(record["raw"])
        cost = float(data["usage"]["cost"])
        if data["model"] != read(path / "request.json")["body"]["model"]:
            return "model", None, cost
        if data["provider"].casefold() != provider.casefold():
            return "route", None, cost
        choice = data["choices"][0]
        if choice["finish_reason"] != "stop":
            return "unfinished", None, cost
        content = choice["message"]["content"]
        obj = json.loads(content[content.index("{"):content.rindex("}")+1])
        frames = {f.strip().upper() for f in obj["frames"]}
        if not isinstance(obj["frames"], list) or not frames or frames - set(cfg["frames"]):
            return "labels", None, cost
        if "NONE" in frames and len(frames) > 1:
            return "mixed", None, cost
        valid = obj.get("narrative") in cfg["narratives"]
        if "NONE" in frames:
            valid = obj.get("narrative") is None
        return "ok" if valid else "narrative", frames, cost
    except (KeyError, AttributeError, IndexError, TypeError, ValueError):
        return "invalid", None, cost


def empty_length(path):
    if not (path / "response.json").exists():
        return False
    record = read(path / "response.json")
    if record["status"] != 200:
        return False
    choice = json.loads(record["raw"])["choices"][0]
    return choice["finish_reason"] == "length" and not choice["message"].get("content")


def run(cfg, args, output=None):
    output = output or OUT
    key = dotenv_values(ROOT / ".env")["OPENROUTER_API_KEY"]
    todo, spent = [], 0
    retry = set(args.retry)
    for name, body in tasks(cfg):
        folder = output / name
        attempts = sorted(folder.glob("a*"))
        for path in attempts:
            if read(path / "request.json")["body"] != body:
                raise ValueError(f"Changed request {name}")
            state, frames, cost = result(path, cfg, cfg["models"][name.split("_")[0]][2])
            if state in {"model", "route"}:
                raise ValueError(f"Unexpected model or provider {name}")
            if cost is None:
                raise ValueError(f"Review unresolved {name}")
            spent += cost
        if name in retry:
            rejected = {"http429", "http402", "http404", "http400", "http403"}
            truncated = (attempts and output.name == "llm" and len(attempts) < 3
                         and state == "unfinished" and empty_length(attempts[-1]))
            if not attempts or (state not in rejected and not truncated):
                raise ValueError(f"Not a retryable request: {name}")
            retry.remove(name)
        elif attempts or args.retry:
            continue
        model = cfg["models"][name.split("_")[0]]
        reserve = (len(json.dumps(body).encode()) * model[4] + body["max_tokens"] * model[5]) / 1e6
        todo.append((name, folder / f"a{len(attempts)+1:03}", body, model[2], reserve))
    if retry:
        raise ValueError("Unknown retry IDs")
    todo = todo[:args.limit]
    print(f"Queued {len(todo)}, already spent ${spent:.5f}", flush=True)
    pending = {}
    sent = done = 0
    stop = False
    with ThreadPoolExecutor(args.workers) as pool:
        while True:
            while not stop and sent < len(todo) and len(pending) < args.workers:
                name, path, body, provider, reserve = todo[sent]
                if spent + sum(t[-1] for t in pending.values()) + reserve > args.max_usd:
                    break
                path.mkdir(parents=True)
                pending[pool.submit(submit, key, path, body)] = todo[sent]
                sent += 1
            if not pending:
                break
            for future in wait(pending, return_when=FIRST_COMPLETED)[0]:
                future.result()
                name, path, body, provider, reserve = pending.pop(future)
                state, frames, cost = result(path, cfg, provider)
                spent += cost or 0
                done += 1
                if state != "ok" or done % 100 == 0 or done == len(todo):
                    print(done, name, state, round(spent, 6), flush=True)
                if state not in ("ok", "narrative"):
                    stop = True
    print(f"Submitted {sent}, reported ${spent:.6f}")
    if stop or sent < len(todo):
        raise SystemExit("Stopped early. Review saved attempts and budget.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-usd", type=float, default=3.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retry", nargs="+", default=[])
    args = parser.parse_args()
    cfg = plan()
    if not args.run:
        print(len(list(tasks(cfg))), "planned calls")
        return
    OUT.mkdir(exist_ok=True, parents=True)
    with FileLock(OUT / "run.lock", timeout=0):
        manifest = OUT / "manifest.json"
        if not manifest.exists():
            save(manifest, cfg)
        if read(manifest) != cfg:
            raise ValueError("Changed tuning plan")
        run(cfg, args)


if __name__ == "__main__":
    main()
