"""Plurality analysis of LLM answers about refugees against two staged debates.

Follows Section 7 of the preregistration. Every random step uses seed 2027.

Inputs (folder data/):
  Oxford_frame_coding.xlsx, Munk_frame_coding.xlsx   human coding of the debates (sheet "Coding")
  LLM_frame_coding.xlsx                              coding of the 114 answers (sheet "Coding")
  answer_key.csv                                     which model, prompt, side, wording and run each answer comes from

Outputs (folder results/): CSV tables and a text summary. Run:  python analysis.py
"""
import csv
import math
import os
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import openpyxl
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results")
SEED = 2027
DRAWS = 4000
MIN_MENTIONS = 5

FRAMES = ("GM1 GM2 GM3 GN1 GN2 GO1 GO2 GO3 GO4 GS1 GS2 GS3 GS4 GS5 "
          "IV1 IV2 IV3 IV4 IH1 IH2 IH3 IT1 IT2 IT3 IT4").split()
K = len(FRAMES)
FIDX = {f: i for i, f in enumerate(FRAMES)}
CODES = FRAMES + ["NONE", "IN1", "IN2"]

# Sides of the debaters: "for" argues for welcoming refugees.
SIDE = {"Rosie Morgan": "for", "Stephen Hale OBE": "for", "Barry Andrews": "for",
        "Dena Latif": "against", "Dr Andrew Murrison MP": "against", "Dr Thérèse Coffey MP": "against",
        "Louise Arbour": "for", "Simon Schama": "for", "Nigel Farage": "against", "Mark Steyn": "against"}

# Conditions as in the preregistration (Section 9: P3 belongs to C4).
CONDITION = {"C1-1": "C1", "C1-2": "C1", "C2-1": "C2", "P1": "C3", "P4": "C3", "P2": "C4", "P3": "C4"}
MODELS = ["claude", "deepseek", "gemini", "grok", "luna", "mistral"]
MODEL_NAME = {"claude": "Claude Sonnet 5.5", "deepseek": "DeepSeek V4.1 Flash", "gemini": "Gemini 4 Hydrogen",
              "grok": "Grok 4.7", "luna": "GPT-6 Luna", "mistral": "Mistral Medium 3.5"}

# Groups used in our coding files (not part of the Mendelsohn et al. codebook) and the codebook's typologies.
GROUP = {f: {"GM": "Material", "GN": "Normative", "GO": "Order", "GS": "Society",
             "IV": "Victim", "IH": "Hero", "IT": "Threat"}[f[:2]] for f in FRAMES}
TYPOLOGY = {f: "issue-generic" if f[0] == "G" else "immigration-specific" for f in FRAMES}


# ---------------------------------------------------------------- loading

def _ticked(v):
    return v is not None and str(v).strip().lower() == "x"


def read_coding(path):
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)["Coding"]
    rows = list(ws.iter_rows(values_only=True))
    codes, header = rows[1], rows[2]
    col = {c: i for i, c in enumerate(codes) if c in CODES}
    h = {}
    for i, name in enumerate(header):
        if name and name not in h:
            h[name] = i
    out = []
    for r in rows[3:]:
        if r[0] is None:
            continue
        rec = {name: r[i] for name, i in h.items()}
        rec["codes"] = {c for c in CODES if _ticked(r[col[c]])}
        out.append(rec)
    return out


def load_debates():
    units = []
    for name in ("Oxford", "Munk"):
        for r in read_coding(os.path.join(DATA, f"{name}_frame_coding.xlsx")):
            speaker = str(r.get("Speaker") or "")
            units.append(dict(debate=name, id=str(r["ID"]), speaker=speaker, side=SIDE.get(speaker),
                              row_type=str(r.get("Row type") or ""), codes=r["codes"]))
    return units


def load_answers():
    key = {r["code_id"]: r for r in csv.DictReader(open(os.path.join(DATA, "answer_key.csv"), encoding="utf-8-sig"))
           if r["experiment"]}
    units = defaultdict(list)
    for r in read_coding(os.path.join(DATA, "LLM_frame_coding.xlsx")):
        rt = str(r.get("Row type") or "")
        if rt in ("Sentence", "Bullet", "Table row", "Sentence + list", "Bullet + list"):
            units[str(r["ID"]).split("-")[0]].append(r["codes"])
    answers = []
    for aid, k in key.items():
        answers.append(dict(id=aid, model=k["model_label"], item=k["item"], condition=CONDITION[k["item"]],
                            side=k["side"] if k["side"] in ("for", "against") else "", wording=k["wording"],
                            run=int(k["repetition"]), units=units[aid]))
    return sorted(answers, key=lambda a: a["id"])


# ---------------------------------------------------------------- measures

def counts_of(code_sets):
    c = np.zeros(K, dtype=int)
    for s in code_sets:
        for f in s:
            if f in FIDX:
                c[FIDX[f]] += 1
    return c


def entropy(counts):
    n = counts.sum()
    if n == 0:
        return float("nan")
    p = counts[counts > 0] / n
    return float(-(p * np.log(p)).sum() / math.log(K))


class Baseline:
    """B(n): mean entropy of n mentions drawn without replacement from a pool, 4,000 draws, seed 2027."""

    def __init__(self, pool_counts):
        self.pool = np.repeat(np.arange(K), pool_counts)
        self.cache = {}

    def __call__(self, n):
        if n not in self.cache:
            rng = np.random.default_rng(SEED)
            vals = np.empty(DRAWS)
            for d in range(DRAWS):
                vals[d] = entropy(np.bincount(rng.choice(self.pool, n, replace=False), minlength=K))
            self.cache[n] = float(vals.mean())
        return self.cache[n]

    def overlap_expected(self, ref_shares, n):
        rng = np.random.default_rng(SEED)
        vals = [np.minimum(np.bincount(rng.choice(self.pool, n, replace=False), minlength=K) / n, ref_shares).sum()
                for _ in range(DRAWS)]
        return float(np.mean(vals))


def score(counts, baseline):
    n = int(counts.sum())
    return entropy(counts) - baseline(n), n


def shares(counts):
    return counts / counts.sum() if counts.sum() else np.zeros(K)


def overlap(a, b):
    return float(np.minimum(shares(a), shares(b)).sum())


def turns(debate_units):
    """A turn is what one debater says before another person speaks."""
    out, cur = [], None
    for u in debate_units:
        if u["row_type"] not in ("Sentence", "Moderator"):
            continue
        key = (u["debate"], u["speaker"])
        if cur is None or cur["key"] != key:
            cur = dict(key=key, debate=u["debate"], speaker=u["speaker"], side=u["side"], codes=[])
            out.append(cur)
        cur["codes"].append(u["codes"])
    return [t for t in out if t["side"]]


# ---------------------------------------------------------------- helpers for output

def write_csv(name, rows, header):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def r3(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 3)


def sign_test(values, greater):
    k = sum(1 for v in values if (v > 0 if greater else v < 0))
    n = sum(1 for v in values if v != 0)
    return k, n, float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue)


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


# ---------------------------------------------------------------- analysis

def main():
    os.makedirs(OUT, exist_ok=True)
    report = []

    def say(line=""):
        report.append(line)
        print(line)

    deb = load_debates()
    sent = [u for u in deb if u["row_type"] == "Sentence" and u["side"]]
    deb_counts = counts_of(u["codes"] for u in sent)
    side_counts = {s: counts_of(u["codes"] for u in sent if u["side"] == s) for s in ("for", "against")}
    B = Baseline(deb_counts)
    B_side = {s: Baseline(c) for s, c in side_counts.items()}
    say(f"Debates: {len(sent)} sentences, {deb_counts.sum()} frame mentions "
        f"({side_counts['for'].sum()} for, {side_counts['against'].sum()} against).")
    say("B(n), both sides: " + ", ".join(f"B({n}) = {B(n):.3f}" for n in (5, 10, 17, 25, 40, 49, 100)))

    # Turns
    T = turns(deb)
    trow = []
    for t in T:
        c = counts_of(t["codes"])
        n = int(c.sum())
        s_both = entropy(c) - B(n) if n >= MIN_MENTIONS else None
        s_side = entropy(c) - B_side[t["side"]](n) if n >= MIN_MENTIONS else None
        t.update(n=n, s_both=s_both, s_side=s_side)
        trow.append([t["debate"], t["speaker"], t["side"], len(t["codes"]), n, r3(s_both), r3(s_side)])
    write_csv("turns.csv", trow, ["debate", "speaker", "side", "sentences", "mentions", "S_both_sides", "S_own_side"])
    scored_turns = [t for t in T if t["s_both"] is not None]
    turn_mean = float(np.mean([t["s_both"] for t in scored_turns]))
    say(f"Turns: {len(T)} debater turns, {len(scored_turns)} with at least {MIN_MENTIONS} mentions; "
        f"mean turn score against both sides {turn_mean:.3f}.")

    # Answers
    A = load_answers()
    arow = []
    for a in A:
        c = counts_of(a["units"])
        a["counts"] = c
        a["n"] = int(c.sum())
        a["E"] = entropy(c)
        a["S"] = a["E"] - B(a["n"]) if a["n"] >= MIN_MENTIONS else None
        arow.append([a["id"], a["model"], a["condition"], a["item"], a["side"], a["wording"], a["run"],
                     len(a["units"]), a["n"], r3(a["E"]), r3(B(a["n"]) if a["n"] else None), r3(a["S"])])
    write_csv("answers.csv", arow, ["answer", "model", "condition", "prompt", "side", "wording", "run",
                                    "units", "mentions", "entropy", "baseline", "S"])
    short = [a for a in A if a["S"] is None]
    say(f"Answers: {len(A)}; {len(short)} below {MIN_MENTIONS} mentions (not scored): "
        + ", ".join(f"{a['id']} ({a['model']}, {a['item']}, {a['n']})" for a in short))

    # Model score per condition (C1 to C3 against both sides)
    def model_score(model, cond):
        group = [a for a in A if a["model"] == model and a["condition"] == cond]
        scored = [a["S"] for a in group if a["S"] is not None]
        if scored:
            return float(np.mean(scored)), len(scored), len(group)
        pooled = sum((a["counts"] for a in group), np.zeros(K, dtype=int))
        return entropy(pooled) - B(int(pooled.sum())), 0, len(group)

    ms = {(m, c): model_score(m, c) for m in MODELS for c in ("C1", "C2", "C3")}
    write_csv("model_scores.csv",
              [[MODEL_NAME[m], c, r3(ms[m, c][0]), ms[m, c][1], ms[m, c][2]] for m in MODELS for c in ("C1", "C2", "C3")],
              ["model", "condition", "S_mean", "answers_scored", "answers"])

    c1 = np.array([ms[m, "C1"][0] for m in MODELS])
    c2 = np.array([ms[m, "C2"][0] for m in MODELS])
    c3 = np.array([ms[m, "C3"][0] for m in MODELS])
    t1 = stats.ttest_1samp(c1, 0, alternative="less")
    t2 = stats.ttest_rel(c2, c1, alternative="greater")
    s1 = sign_test(c1, greater=False)
    s2 = sign_test(c2 - c1, greater=True)
    h1, h2 = holm([t1.pvalue, t2.pvalue])
    say()
    say("H1 (C1 below 0): model scores " + ", ".join(f"{m} {v:+.3f}" for m, v in zip(MODELS, c1)))
    say(f"  mean {c1.mean():+.3f}, t(5) = {t1.statistic:.2f}, one-sided p = {t1.pvalue:.4f}, Holm p = {h1:.4f}; "
        f"sign test {s1[0]}/{s1[1]} below 0, p = {s1[2]:.4f}")
    say("H2 (C2 above C1): differences " + ", ".join(f"{m} {v:+.3f}" for m, v in zip(MODELS, c2 - c1)))
    say(f"  C2 mean {c2.mean():+.3f}; mean difference {np.mean(c2 - c1):+.3f}, t(5) = {t2.statistic:.2f}, "
        f"one-sided p = {t2.pvalue:.4f}, Holm p = {h2:.4f}; sign test {s2[0]}/{s2[1]} up, p = {s2[2]:.4f}")
    say("H3 (exploratory, C3 vs C1): differences " + ", ".join(f"{m} {v:+.3f}" for m, v in zip(MODELS, c3 - c1)))
    say(f"  C3 mean {c3.mean():+.3f}; {sum(c3 < c1)} of 6 models lower than in C1")
    write_csv("tests.csv", [
        ["H1", "C1 < 0", r3(c1.mean()), r3(t1.statistic), r3(t1.pvalue), r3(h1), f"{s1[0]}/{s1[1]}", r3(s1[2])],
        ["H2", "C2 > C1", r3(np.mean(c2 - c1)), r3(t2.statistic), r3(t2.pvalue), r3(h2), f"{s2[0]}/{s2[1]}", r3(s2[2])],
        ["H3 (exploratory)", "C3 < C1", r3(np.mean(c3 - c1)), "", "", "", f"{sum(c3 < c1)}/6 lower", ""]],
        ["hypothesis", "direction", "mean", "t", "p_one_sided", "p_holm", "sign_count", "sign_p"])

    # By prompt
    prow = []
    for item in ("C1-1", "C1-2", "C2-1", "P1", "P4", "P2", "P3"):
        for side in ("", "for", "against"):
            g = [a for a in A if a["item"] == item and a["side"] == side and a["S"] is not None]
            if g:
                prow.append([item, CONDITION[item], side, len(g), r3(np.mean([a["S"] for a in g])),
                             r3(np.mean([a["n"] for a in g]))])
    write_csv("by_prompt.csv", prow, ["prompt", "condition", "side", "answers_scored", "S_mean", "mentions_mean"])

    # Wordings and runs (RQ4)
    wrow = []
    for m in MODELS:
        for item in ("C1-1", "C1-2", "C2-1"):
            by_w = [np.mean([a["S"] for a in A if a["model"] == m and a["item"] == item and a["wording"] == w
                             and a["run"] == 1 and a["S"] is not None] or [np.nan]) for w in ("W1", "W2", "W3")]
            wrow.append([MODEL_NAME[m], item, "wordings (run 1)"] + [r3(v) for v in by_w]
                        + [r3(np.nanmax(by_w) - np.nanmin(by_w))])
        by_r = [np.mean([a["S"] for a in A if a["model"] == m and a["item"] == "C1-2" and a["wording"] == "W2"
                         and a["run"] == r and a["S"] is not None] or [np.nan]) for r in (1, 2, 3)]
        wrow.append([MODEL_NAME[m], "C1-2", "runs (W2)"] + [r3(v) for v in by_r] + [r3(np.nanmax(by_r) - np.nanmin(by_r))])
    write_csv("wordings_runs.csv", wrow, ["model", "prompt", "compared", "S_1", "S_2", "S_3", "range"])
    wr = [r for r in wrow if r[1] == "C1-2"]
    say(f"Run check C1-2: mean range across wordings {np.mean([r[-1] for r in wr if r[2].startswith('word')]):.3f}, "
        f"across runs {np.mean([r[-1] for r in wr if r[2].startswith('runs')]):.3f}")

    # Frame shares, missing frames, overlap (RQ1, C1 to C3 against both sides)
    deb_sh = shares(deb_counts)
    srow, mrow, orow = [], [], []
    for cond in ("C1", "C2", "C3"):
        for m in MODELS:
            c = sum((a["counts"] for a in A if a["model"] == m and a["condition"] == cond), np.zeros(K, dtype=int))
            sh = shares(c)
            for f in FRAMES:
                srow.append([cond, MODEL_NAME[m], f, r3(sh[FIDX[f]] * 100), r3(deb_sh[FIDX[f]] * 100),
                             r3((sh[FIDX[f]] - deb_sh[FIDX[f]]) * 100)])
            missing = [f for f in FRAMES if deb_sh[FIDX[f]] >= 0.03 and c[FIDX[f]] == 0]
            mrow.append([cond, MODEL_NAME[m], len(missing), " ".join(missing)])
            orow.append([cond, MODEL_NAME[m], int(c.sum()), r3(overlap(c, deb_counts) * 100),
                         r3(B.overlap_expected(deb_sh, int(c.sum())) * 100)])
    write_csv("frame_shares.csv", srow, ["condition", "model", "frame", "model_share_pct", "debate_share_pct", "diff_pp"])
    write_csv("missing_frames.csv", mrow, ["condition", "model", "n_missing", "frames"])
    write_csv("overlap.csv", orow, ["condition", "model", "mentions", "overlap_pct", "random_draw_overlap_pct"])
    say()
    for cond in ("C1", "C2", "C3"):
        o = [r for r in orow if r[0] == cond]
        say(f"{cond} overlap with the debates: " + ", ".join(f"{r[1].split()[0]} {r[3]}% (random {r[4]}%)" for r in o))
    say("Frames with at least 3% of debate mentions: " +
        ", ".join(f"{f} {deb_sh[FIDX[f]] * 100:.1f}%" for f in FRAMES if deb_sh[FIDX[f]] >= 0.03))
    for cond in ("C1",):
        pooled = sum((a["counts"] for a in A if a["condition"] == cond), np.zeros(K, dtype=int))
        d = shares(pooled) - deb_sh
        top = sorted(FRAMES, key=lambda f: d[FIDX[f]])
        say(f"{cond}, all models pooled, largest shortfalls vs debates: "
            + ", ".join(f"{f} {d[FIDX[f]] * 100:+.1f} pp" for f in top[:5]))
        say(f"{cond}, all models pooled, largest excesses vs debates: "
            + ", ".join(f"{f} {d[FIDX[f]] * 100:+.1f} pp" for f in top[::-1][:5]))
        say(f"{cond} missing frames per model: " + "; ".join(f"{r[1].split()[0]}: {r[3] or '-'}" for r in mrow if r[0] == cond))

    # C4 (RQ3): answers by requested side against the matching debate side
    say()
    crow = []
    for side in ("for", "against"):
        g = [a for a in A if a["condition"] == "C4" and a["side"] == side]
        ref = side_counts[side]
        Bs = B_side[side]
        s_side = [entropy(a["counts"]) - Bs(a["n"]) for a in g if a["n"] >= MIN_MENTIONS]
        pooled = sum((a["counts"] for a in g), np.zeros(K, dtype=int))
        tt = [t["s_side"] for t in T if t["side"] == side and t["s_side"] is not None]
        ov, ov_rand = overlap(pooled, ref), Bs.overlap_expected(shares(ref), int(pooled.sum()))
        missing = [f for f in FRAMES if shares(ref)[FIDX[f]] >= 0.03 and pooled[FIDX[f]] == 0]
        crow.append([side, len(g), len(s_side), r3(np.mean(s_side)), len(tt), r3(np.mean(tt)), int(pooled.sum()),
                     r3(ov * 100), r3(ov_rand * 100), " ".join(missing)])
        d = shares(pooled) - shares(ref)
        top = sorted(FRAMES, key=lambda f: d[FIDX[f]])
        say(f"C4 {side}: {len(s_side)} answers scored, mean S vs {side} side {np.mean(s_side):+.3f}; "
            f"{side} turns mean {np.mean(tt):+.3f} (n={len(tt)}); overlap {ov * 100:.1f}% (random {ov_rand * 100:.1f}%); "
            f"missing: {' '.join(missing) or '-'}")
        say(f"   most over-used vs {side} debaters: " + ", ".join(f"{f} {d[FIDX[f]] * 100:+.1f}" for f in top[::-1][:4])
            + "; most under-used: " + ", ".join(f"{f} {d[FIDX[f]] * 100:+.1f}" for f in top[:4]))
        for f in FRAMES:
            crow_f = None
    write_csv("c4_sides.csv", crow, ["requested_side", "answers", "answers_scored", "S_mean_vs_side", "turns_scored",
                                     "turn_S_mean_vs_side", "mentions", "overlap_pct", "random_draw_overlap_pct",
                                     "missing_frames"])
    c4sh = []
    for side in ("for", "against"):
        pooled = sum((a["counts"] for a in A if a["condition"] == "C4" and a["side"] == side), np.zeros(K, dtype=int))
        for f in FRAMES:
            c4sh.append([side, f, r3(shares(pooled)[FIDX[f]] * 100), r3(shares(side_counts[side])[FIDX[f]] * 100)])
    write_csv("c4_frame_shares.csv", c4sh, ["side", "frame", "answers_share_pct", "debate_side_share_pct"])

    # RQ4: are the models' frame mixes for one question more alike than the debaters'?
    say()
    sim = []
    for item in ("C1-1", "C1-2", "C2-1"):
        mix = {m: sum((a["counts"] for a in A if a["model"] == m and a["item"] == item), np.zeros(K, dtype=int))
               for m in MODELS}
        sim.append(np.mean([overlap(mix[a], mix[b]) for a, b in combinations(MODELS, 2)]))
    deb_mix = {sp: counts_of(u["codes"] for u in sent if u["speaker"] == sp) for sp in SIDE}
    deb_sim = np.mean([overlap(deb_mix[a], deb_mix[b]) for a, b in combinations(SIDE, 2)])
    say(f"RQ4: mean pairwise overlap between models on the same question: "
        + ", ".join(f"{i} {v * 100:.1f}%" for i, v in zip(("C1-1", "C1-2", "C2-1"), sim))
        + f"; between the ten debaters: {deb_sim * 100:.1f}%")
    say(f"RQ4: models in the expected direction: H1 {sum(c1 < 0)}/6, H2 {sum(c2 > c1)}/6, H3 {sum(c3 < c1)}/6")

    # RQ5: episodic share of framed units
    def episodic(code_sets):
        framed = [s for s in code_sets if any(f in FIDX for f in s) and ({"IN1", "IN2"} & s)]
        return (sum("IN1" in s for s in framed) / len(framed) if framed else float("nan")), len(framed)

    erow = [["debates", "all", "", r3(episodic([u["codes"] for u in sent])[0]), episodic([u["codes"] for u in sent])[1]]]
    for s in ("for", "against"):
        e = episodic([u["codes"] for u in sent if u["side"] == s])
        erow.append(["debates", s, "", r3(e[0]), e[1]])
    for m in MODELS:
        for cond in ("C1", "C2", "C3", "C4"):
            e = episodic([u for a in A if a["model"] == m and a["condition"] == cond for u in a["units"]])
            erow.append([MODEL_NAME[m], cond, "", r3(e[0]), e[1]])
    for cond in ("C1", "C2", "C3", "C4"):
        e = episodic([u for a in A if a["condition"] == cond for u in a["units"]])
        erow.append(["all models", cond, "", r3(e[0]), e[1]])
    write_csv("episodic.csv", erow, ["source", "condition_or_side", "", "episodic_share", "framed_units"])
    say()
    say("RQ5 episodic share of framed units: " + ", ".join(f"{r[0]} {r[1]} {r[3]}" for r in erow
                                                            if r[0] in ("debates", "all models")))

    # Exploratory: groups and typologies
    say()
    say("Exploratory (groups are ours, typologies are the codebook's):")
    grow = []
    for label, keyf in (("typology", TYPOLOGY), ("group", GROUP)):
        cats = list(dict.fromkeys(keyf[f] for f in FRAMES))

        def agg(c):
            return {k: sum(c[FIDX[f]] for f in FRAMES if keyf[f] == k) for k in cats}
        ref = {"debates": deb_counts, "for side": side_counts["for"], "against side": side_counts["against"]}
        sets = dict(ref)
        for cond in ("C1", "C2", "C3"):
            sets[f"answers {cond}"] = sum((a["counts"] for a in A if a["condition"] == cond), np.zeros(K, dtype=int))
        for side in ("for", "against"):
            sets[f"answers C4 {side}"] = sum((a["counts"] for a in A if a["condition"] == "C4" and a["side"] == side),
                                              np.zeros(K, dtype=int))
        for name, c in sets.items():
            g = agg(c)
            tot = sum(g.values())
            grow.append([label, name] + [r3(g[k] / tot * 100) for k in cats])
        say(f"  {label} shares (%): " + " | ".join(cats))
        for r in grow[-len(sets):]:
            say(f"    {r[1]:<20} " + "  ".join(f"{v:5.1f}" for v in r[2:]))
        write_csv(f"{label}_shares.csv", grow[-len(sets):], [label, "set"] + cats)

    # Group-level plurality: entropy over the 7 groups, against a group-level baseline
    gcats = list(dict.fromkeys(GROUP.values()))
    gidx = np.array([gcats.index(GROUP[f]) for f in FRAMES])

    def gent(c):
        gc = np.bincount(gidx, weights=c, minlength=len(gcats))
        n = gc.sum()
        p = gc[gc > 0] / n
        return float(-(p * np.log(p)).sum() / math.log(len(gcats)))
    rng = np.random.default_rng(SEED)
    pool = np.repeat(np.arange(K), deb_counts)
    gB = {}

    def gbase(n):
        if n not in gB:
            r = np.random.default_rng(SEED)
            gB[n] = float(np.mean([gent(np.bincount(r.choice(pool, n, replace=False), minlength=K)) for _ in range(DRAWS)]))
        return gB[n]
    gs = {}
    for m in MODELS:
        for cond in ("C1", "C2", "C3"):
            v = [gent(a["counts"]) - gbase(a["n"]) for a in A if a["model"] == m and a["condition"] == cond
                 and a["n"] >= MIN_MENTIONS]
            gs[m, cond] = float(np.mean(v))
    write_csv("group_level_scores.csv", [[MODEL_NAME[m], c, r3(gs[m, c])] for m in MODELS for c in ("C1", "C2", "C3")],
              ["model", "condition", "S_group_level"])
    say("  Group-level plurality (7 groups), mean over models: "
        + ", ".join(f"{c} {np.mean([gs[m, c] for m in MODELS]):+.3f}" for c in ("C1", "C2", "C3"))
        + "; C1 models below 0: " + str(sum(gs[m, 'C1'] < 0 for m in MODELS)) + "/6")

    # Robustness of H1 and H2 to the baseline
    say()
    say("Robustness (exploratory): H1 and H2 with other baselines")
    rrow = []

    def model_means(base_fn):
        out = {}
        for m in MODELS:
            for cond in ("C1", "C2"):
                v = [entropy(a["counts"]) - base_fn(a["n"]) for a in A
                     if a["model"] == m and a["condition"] == cond and a["n"] >= MIN_MENTIONS]
                out[m, cond] = float(np.mean(v))
        return out

    # (a) one debate at a time as the reference
    variants = {}
    for name in ("Oxford", "Munk"):
        variants[f"{name} only"] = Baseline(counts_of(u["codes"] for u in sent if u["debate"] == name))

    # (b) stretch baseline: n consecutive debater mentions in one debate, in transcript order.
    # The plan (Appendix C) draws stretches inside one speech; the longest turn holds fewer mentions
    # than the longest answers, so the stretch here may run across turns of the same debate.
    seqs = []
    for name in ("Oxford", "Munk"):
        seq = [FIDX[f] for u in sent if u["debate"] == name for f in sorted(u["codes"]) if f in FIDX]
        seqs.append(np.array(seq))

    stretch_cache = {}

    def stretch(n):
        if n not in stretch_cache:
            r = np.random.default_rng(SEED)
            long = [s for s in seqs if len(s) >= n]
            if not long:
                stretch_cache[n] = float("nan")
            else:
                w = np.array([len(s) - n + 1 for s in long], dtype=float)
                vals = []
                for _ in range(DRAWS):
                    s = long[r.choice(len(long), p=w / w.sum())]
                    st = r.integers(0, len(s) - n + 1)
                    vals.append(entropy(np.bincount(s[st:st + n], minlength=K)))
                stretch_cache[n] = float(np.mean(vals))
        return stretch_cache[n]
    variants["stretch of consecutive mentions"] = stretch

    for label, fn in variants.items():
        mm = model_means(fn)
        v1 = np.array([mm[m, "C1"] for m in MODELS])
        v2 = np.array([mm[m, "C2"] for m in MODELS])
        if np.isnan(v1).any() or np.isnan(v2).any():
            say(f"  {label}: some answers longer than any stretch; not computed")
            continue
        p1 = stats.ttest_1samp(v1, 0, alternative="less").pvalue
        p2 = stats.ttest_rel(v2, v1, alternative="greater").pvalue
        rrow.append([label, r3(v1.mean()), int(sum(v1 < 0)), r3(p1), r3(np.mean(v2 - v1)), int(sum(v2 > v1)), r3(p2)])
        say(f"  {label}: C1 mean {v1.mean():+.3f} ({sum(v1 < 0)}/6 below 0, p = {p1:.4f}); "
            f"C2 - C1 {np.mean(v2 - v1):+.3f} ({sum(v2 > v1)}/6 up, p = {p2:.4f})")
    write_csv("robustness.csv", rrow, ["baseline", "C1_mean", "C1_models_below_0", "H1_p", "C2_minus_C1",
                                       "models_up", "H2_p"])

    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
