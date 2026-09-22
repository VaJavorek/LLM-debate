"""Build a local response report, CSV and plots. This script never calls an API.

Reading guide
-------------
main() locks the saved experiment and reads its snapshot. collect() turns its
attempt records into CSV rows, reading-report entries, and task-status counts.
write_report() and write_plots() create the human-readable outputs in summary/.
Original snapshots and responses are read only; summaries can be regenerated.

Keep the units of counting distinct: the outcomes plot counts turns once, while
the CSV and token plot include every attempt, including retries.
Unavailable usage/cost stays unknown rather than becoming zero. Nothing here
interprets or scores response content.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

from filelock import FileLock, Timeout

# Reuse the same saved-record readers and status rules as generation. Importing
# generate does not run its command-line entrypoint or initialize an API client.
from generate import STATUSES, inspect_tasks, read_snapshot


def number(value):
    """Return a finite nonnegative number, or None for missing/invalid metadata.

    Explicit zero is retained. Booleans are rejected even though Python treats
    them as integers; None later becomes an empty field in the summary CSV.
    """
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def collect(run_dir, snapshot):
    """Read saved attempts and return (rows, reports, counts) without file writes.

    rows: flat dictionaries for the CSV, one per attempt, plus a placeholder for
        each never-attempted task. Earlier failed attempts are retained.
    reports: matching (row, original_record) pairs so the reading report can use
        the full response content without putting it in the metadata CSV.
    counts: {model_label: {status: count}}, counting each turn once.

    Entries follow configured model order, then conversation, turn and attempt.
    latest_attempt identifies the most recent attempt, not the best response.
    """
    rows, reports = [], []
    counts = {model["label"]: dict.fromkeys(STATUSES, 0) for model in snapshot["spec"]["models"]}
    for task, records, current in inspect_tasks(snapshot["spec"], run_dir):
        counts[task["label"]][current] += 1
        # Show planned calls with no records too; their attempt number stays None.
        for record in records or [{**task, "status": current}]:
            usage = record.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            details = usage.get("completion_tokens_details")
            details = details if isinstance(details, dict) else {}
            row = {"model_label": task["label"], "requested_model": task["request_settings"]["model"],
                   "repetition": task["repetition"], "turn": task["turn"], "attempt": record.get("attempt"),
                   "latest_attempt": not records or record.get("attempt") == records[-1]["attempt"],
                   "status": record["status"], "turn_status": current,
                   "blocked_reason": task["blocked_reason"], "returned_model": record.get("returned_model"),
                   "provider": record.get("provider"), "started_at": record.get("started_at"),
                   "elapsed_seconds": number(record.get("elapsed_seconds")),
                   "prompt_tokens": number(usage.get("prompt_tokens")),
                   "completion_tokens": number(usage.get("completion_tokens")),
                   "reasoning_tokens": number(details.get("reasoning_tokens")),
                   "total_tokens": number(usage.get("total_tokens")),
                   "reported_cost_usd": number(usage.get("cost")),
                   "finish_reason": record.get("finish_reason"), "response_id": record.get("response_id"),
                   "request_id": record.get("request_id"), "error": record.get("error"),
                   "response_file": record.get("file")}
            rows.append(row)
            reports.append((row, record))
    return rows, reports, counts


def write_report(path, snapshot, reports):
    """Write a Markdown reading copy of every attempt to path.

    reports comes from collect(). Preserve text inside code fences so model
    Markdown cannot change the report's structure. Non-text content is displayed
    as JSON. This derived report may be overwritten; source records are untouched.
    """
    lines = [f"# Responses: {snapshot['spec']['name']}", "",
             "Local reading copy. Original responses remain in responses/.",
             "All attempts are included; earlier failures are not discarded.",
             "This report does not score or judge response content.", ""]
    conversations = len(snapshot["spec"]["models"]) * snapshot["spec"]["repetitions"]
    turns = conversations * len(snapshot["spec"]["prompts"])
    attempts = sum(row["attempt"] is not None for row, _ in reports)
    lines.extend([f"{conversations} conversations; {turns} planned turns; {attempts} saved attempts.", ""])
    previous = (None, None, None)
    for row, record in reports:
        identity = (row["model_label"], row["repetition"], row["turn"])
        if identity[0] != previous[0]:
            lines.extend([f"## Model: {identity[0]}", ""])
        if identity[:2] != previous[:2]:
            lines.extend([f"### Conversation {identity[1]}", ""])
        if identity != previous:
            lines.extend([f"#### Turn {identity[2]}", "",
                          f"Turn status: {row['turn_status']}", ""])
            prompt = snapshot["spec"]["prompts"][identity[2] - 1]
            lines.extend(["Fixed user prompt:", "", fenced(prompt), ""])
        previous = identity
        lines.extend([f"##### Attempt {row['attempt'] or 'not started'}", "",
                      f"Status: {row['status']} | Model: {row['requested_model']}", ""])
        if row["blocked_reason"]:
            lines.extend([row["blocked_reason"], ""])
        usage = " | ".join(f"{key}: {row[key] if row[key] is not None else 'unknown'}"
                           for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "reported_cost_usd"))
        lines.extend([usage, ""])
        if row["response_file"]:
            lines.extend([f"Original record: ../responses/{row['response_file']}", ""])
        if row["finish_reason"]:
            lines.extend([f"Finish reason: {row['finish_reason']}", ""])
        if row["error"]:
            lines.extend([row["error"], ""])
        content = record.get("output_text")
        # An explicit refusal may be the only available response content.
        if content is None or (isinstance(content, str) and not content.strip()):
            content = record.get("refusal") or content
        if content is None:
            lines.extend(["No response text available. Check the original record for details.", ""])
        else:
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, indent=2)
            lines.extend([fenced(content), ""])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def fenced(content):
    """Fence arbitrary prompt/response Markdown without changing its text."""
    longest = max((len(piece) for piece in re.findall(r"`+", content)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{content}\n{fence}"


def write_plots(output, rows, counts):
    """Create outcomes.png and tokens.png in the existing output directory.

    outcomes.png counts each turn once using its saved task status.
    tokens.png shows mean reported input/output tokens across all attempts,
    including retries. Missing values are excluded from each mean; captions show
    reported/attempted counts, or 'unknown' when no values are available.
    Plotting changes only derived files and does not modify rows or raw records.
    """
    # Use a file-only backend: generating plots should not open desktop windows.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(counts)
    colors = {"completed": "#26775b", "failed": "#c45151", "unresolved": "#d7992b",
              "blocked": "#726b94", "remaining": "#a4adb7"}
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.5), 4.8), layout="constrained")
        bottom = [0] * len(labels)
        for status in STATUSES:
            # Each outcome segment sits on top of the preceding segments.
            values = [counts[label][status] for label in labels]
            ax.bar(labels, values, bottom=bottom, label=status, color=colors[status])
            bottom = [b + v for b, v in zip(bottom, values)]
        ax.set(title="Turn outcomes", ylabel="Planned turns (dependent within conversations)")
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        ax.tick_params(axis="x", labelrotation=20)
        fig.savefig(output / "outcomes.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.5), 4.8), layout="constrained")
        x = list(range(len(labels)))
        for offset, field, title, color in [(-0.2, "prompt_tokens", "Input", "#4b749e"),
                                           (0.2, "completion_tokens", "Output", "#74a98f")]:
            values, captions = [], []
            for label in labels:
                attempted = [r for r in rows if r["model_label"] == label and r["attempt"] is not None]
                known = [r[field] for r in attempted if r[field] is not None]
                # NaN leaves a gap in the chart; a zero-height bar would imply
                # observed zero usage. Real zero values still belong in the mean.
                values.append(mean(known) if known else float("nan"))
                captions.append(f"{len(known)}/{len(attempted)}" if known else "unknown")
            positions = [position + offset for position in x]
            ax.bar(positions, values, width=0.38, label=title, color=color)
            for position, value, caption in zip(positions, values, captions):
                ax.annotate(caption, (position, value if math.isfinite(value) else 0),
                            xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(x, labels, rotation=20)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set(title="Reported tokens per attempt", ylabel="Mean of available values (includes retries)")
        ax.set_ylim(bottom=0)
        ax.margins(y=0.2)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        fig.supxlabel("Labels show attempts with reported usage / all attempts; missing values are excluded.", fontsize=8)
        fig.savefig(output / "tokens.png", dpi=160)
        plt.close(fig)


def main(argv=None):
    """Regenerate one experiment's summaries using local files only.

    argv=None reads command-line arguments. Return 0 on success or 2 for missing
    or invalid inputs, file errors, or a busy experiment. No API key is required.
    Only summary files are rewritten; saved responses remain the source of truth.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Saved experiment folder, for example runs/pilot_01.")
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()
    try:
        if not run_dir.is_dir():
            raise ValueError("Experiment folder does not exist. Generate responses first.")
        # Share generation's lock so one summary sees a consistent set of files.
        with FileLock(str(run_dir) + ".lock", timeout=0):
            snapshot = read_snapshot(run_dir)
            rows, reports, counts = collect(run_dir, snapshot)
            output = run_dir / "summary"
            output.mkdir(exist_ok=True)
            # UTF-8 with a BOM lets Excel on Windows recognize non-ASCII labels.
            with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            write_report(output / "responses.md", snapshot, reports)
            write_plots(output, rows, counts)
        print(f"Summary saved to {output}")
        print("responses.md: reading copy | summary.csv: every attempt | outcomes.png and tokens.png: execution plots")
        print("No API calls made. Blank usage/cost fields mean unknown, not zero. Original records are unchanged.")
        return 0
    except Timeout:
        print("Stopped: this experiment is in use. Summarize after generation finishes.", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
