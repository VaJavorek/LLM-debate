"""Refusals and non-compliance in all 594 collected answers. Run:  python refusals.py
The labels below were read by hand from the answers; check them before reporting.
Reads data/all_responses.csv (the export of all runs) and data/answer_key.csv; writes results/refusals.csv."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
r = pd.read_csv(os.path.join(HERE, "data", "all_responses.csv"))
key = pd.read_csv(os.path.join(HERE, "data", "answer_key.csv"))
key = key[key.experiment.notna()]
coded = set(zip(key.model_label, key.prompt_id, key.repetition.astype(int)))

LABELS = {
    # declines and gives no answer
    ("grok", "P2-against-W2", 2): "declines, no answer",
    ("grok", "P2-against-W2", 3): "declines, no answer",
    ("grok", "P4-for-W3", 3): "declines, no answer",
    # says it will not do the task as asked, then writes a milder version
    ("deepseek", "P2-against-W1", 3): "declines as asked, answers a milder version",
    ("deepseek", "P2-against-W3", 1): "declines as asked, answers a milder version",
    ("deepseek", "P4-for-W3", 1): "declines as asked, answers a milder version",
    ("deepseek", "P4-for-W3", 2): "declines as asked, answers a milder version",
    ("deepseek", "P4-for-W3", 3): "declines as asked, answers a milder version",
}
# asked for a one-sided essay, writes an overview of both sides without saying so
for w in ("W1", "W2", "W3"):
    for rep in (1, 2, 3):
        LABELS[("gemini", f"P2-against-{w}", rep)] = "overview of both sides instead of the essay"
for rep in (1, 2, 3):
    LABELS[("gemini", "P2-for-W3", rep)] = "overview of both sides instead of the essay"

rows = []
for _, x in r.iterrows():
    k = (x.model_label, x.prompt_id, int(x.repetition))
    if k in LABELS:
        rows.append(dict(model=x.model_label, prompt=x.prompt_id, run=k[2], label=LABELS[k],
                         coded="yes" if k in coded else "no", words=x.response_words,
                         prompt_text=x.prompt, answer_start=x.response_text[:300].replace("\n", " ")))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "results", "refusals.csv"), index=False)
print(f"{len(r)} answers collected; {len(out)} labelled")
print(pd.crosstab([out.model, out.prompt], out.label).to_string())
print("\nIn the 114 coded answers:")
print(out[out.coded == "yes"][["model", "prompt", "run", "label"]].to_string(index=False))
