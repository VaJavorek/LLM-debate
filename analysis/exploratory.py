"""Exploratory analyses beyond the preregistration. Run after analysis.py:  python exploratory.py
Writes results/explore_*.csv, results/explore_summary.txt and figures/explore_length.(pdf|png)."""
import os

import numpy as np
from scipy import stats

from analysis import (DRAWS, FRAMES, FIDX, K, MIN_MENTIONS, MODEL_NAME, MODELS, OUT, SEED, Baseline,
                      counts_of, entropy, load_answers, load_debates, overlap, r3, shares, turns, write_csv)

report = []


def say(line=""):
    report.append(line)
    print(line)


deb = load_debates()
sent = [u for u in deb if u["row_type"] == "Sentence" and u["side"]]
deb_counts = counts_of(u["codes"] for u in sent)
side_counts = {s: counts_of(u["codes"] for u in sent if u["side"] == s) for s in ("for", "against")}
B = Baseline(deb_counts)
A = load_answers()
for a in A:
    a["counts"] = counts_of(a["units"])
    a["n"] = int(a["counts"].sum())
    a["S"] = entropy(a["counts"]) - B(a["n"])
T = turns(deb)
for t in T:
    t["counts"] = counts_of(t["codes"])
    t["n"] = int(t["counts"].sum())
    t["S"] = entropy(t["counts"]) - B(t["n"]) if t["n"] >= MIN_MENTIONS else None

# ------------------------------------------------------------------ 1. S and length
say("1. Does S depend on the number of mentions?")
n = np.array([a["n"] for a in A])
s = np.array([a["S"] for a in A])
rho = stats.spearmanr(n, s)
say(f"  All 114 answers: Spearman rho = {rho.statistic:.2f}, p = {rho.pvalue:.4f}")
rows = []
for cond in ("C1", "C2", "C3", "C4"):
    m = np.array([a["condition"] == cond for a in A])
    r = stats.spearmanr(n[m], s[m])
    rows.append([cond, int(m.sum()), r3(r.statistic), round(r.pvalue, 4)])
    say(f"  {cond}: rho = {r.statistic:+.2f} (p = {r.pvalue:.3f}, {m.sum()} answers)")
# within prompt: rank S and n inside each prompt and side, then correlate
keys = sorted({(a["item"], a["side"]) for a in A})
rs, rn = [], []
for k in keys:
    idx = [i for i, a in enumerate(A) if (a["item"], a["side"]) == k]
    if len(idx) >= 3:
        rs += list(stats.rankdata(s[idx]) / len(idx))
        rn += list(stats.rankdata(n[idx]) / len(idx))
r = stats.spearmanr(rn, rs)
rows.append(["within prompt and side", len(rs), r3(r.statistic), round(r.pvalue, 4)])
say(f"  Within prompt and side (ranks): rho = {r.statistic:+.2f}, p = {r.pvalue:.3f}")
tn = np.array([t["n"] for t in T if t["S"] is not None])
ts = np.array([t["S"] for t in T if t["S"] is not None])
r = stats.spearmanr(tn, ts)
rows.append(["debate turns", len(tn), r3(r.statistic), round(r.pvalue, 4)])
say(f"  Debate turns ({len(tn)}): rho = {r.statistic:+.2f}, p = {r.pvalue:.3f}")
write_csv("explore_length.csv", rows, ["set", "n", "spearman_rho", "p"])

# ------------------------------------------------------------------ 2. Side lean
say()
say("2. Is the frame mix closer to the debaters for or against refugees?")
say("  lean = overlap with the against side minus overlap with the for side (positive = closer to against).")
say("  Null: n mentions drawn from all debater mentions, 4,000 draws; p two-sided.")
pool = np.repeat(np.arange(K), deb_counts)
sf, sa = shares(side_counts["for"]), shares(side_counts["against"])


def lean(c):
    return overlap(c, side_counts["against"]) - overlap(c, side_counts["for"])


def null_lean(nn):
    rng = np.random.default_rng(SEED)
    return np.array([lean(np.bincount(rng.choice(pool, nn, replace=nn > len(pool)), minlength=K)) for _ in range(DRAWS)])


rows = []
for cond in ("C1", "C2", "C3"):
    for m in MODELS + ["all"]:
        group = [a for a in A if a["condition"] == cond and (m == "all" or a["model"] == m)]
        c = sum((a["counts"] for a in group), np.zeros(K, dtype=int))
        nn = int(c.sum())
        obs = lean(c)
        null = null_lean(nn)
        p = float((np.abs(null - null.mean()) >= abs(obs - null.mean())).mean())
        rows.append([cond, MODEL_NAME.get(m, "all models"), nn, r3(overlap(c, side_counts["for"])),
                     r3(overlap(c, side_counts["against"])), r3(obs), r3(null.mean()), round(p, 4)])
        if m == "all" or cond == "C1":
            say(f"  {cond} {MODEL_NAME.get(m, 'all models'):20s} for {overlap(c, side_counts['for']):.3f}  "
                f"against {overlap(c, side_counts['against']):.3f}  lean {obs:+.3f} (random {null.mean():+.3f}, p = {p:.3f})")
# reference: each debater, without their own mentions in their side's pool
for t_speaker in sorted({u["speaker"] for u in sent}):
    own = counts_of(u["codes"] for u in sent if u["speaker"] == t_speaker)
    side = next(u["side"] for u in sent if u["speaker"] == t_speaker)
    f = side_counts["for"] - (own if side == "for" else 0)
    ag = side_counts["against"] - (own if side == "against" else 0)
    rows.append(["debater", t_speaker + f" ({side})", int(own.sum()), r3(overlap(own, f)), r3(overlap(own, ag)),
                 r3(overlap(own, ag) - overlap(own, f)), "", ""])
deb_rows = [r for r in rows if r[0] == "debater"]
say("  Debaters (own side pool without them): "
    + "; ".join(f"{r[1]} {r[5]:+.3f}" for r in deb_rows))
correct = sum((r[5] > 0) == r[1].endswith("(against)") for r in deb_rows)
say(f"  Lean points to the debater's own side for {correct} of {len(deb_rows)} debaters.")
write_csv("explore_side_lean.csv", rows, ["condition", "model", "mentions", "overlap_for", "overlap_against",
                                          "lean", "lean_random", "p"])

# ------------------------------------------------------------------ 3. Frame persistence
say()
say("3. How densely and how persistently are frames used?")


def persistence(seqs):
    """Share of pairs of consecutive framed units that share at least one frame; frames per framed unit."""
    same = pairs = 0
    per_unit = []
    for seq in seqs:
        framed = [set(x) & set(FRAMES) for x in seq]
        framed = [x for x in framed if x]
        per_unit += [len(x) for x in framed]
        for a_, b_ in zip(framed, framed[1:]):
            pairs += 1
            same += bool(a_ & b_)
    return same / pairs, float(np.mean(per_unit)), pairs


rows = []
p_deb = persistence([t["codes"] for t in T])
rows.append(["debate turns", r3(p_deb[0]), r3(p_deb[1]), p_deb[2]])
for cond in ("C1", "C2", "C3", "C4"):
    p_ = persistence([a["units"] for a in A if a["condition"] == cond])
    rows.append([f"answers {cond}", r3(p_[0]), r3(p_[1]), p_[2]])
for m in MODELS:
    p_ = persistence([a["units"] for a in A if a["model"] == m])
    rows.append([f"answers {MODEL_NAME[m]}", r3(p_[0]), r3(p_[1]), p_[2]])
for r in rows:
    say(f"  {r[0]:32s} next unit repeats a frame {r[1]:.3f}   frames per framed unit {r[2]:.2f}")


# the same share expected if units were shuffled (keeps density, removes order)
def shuffled(seqs, reps=200):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(reps):
        sh = []
        for seq in seqs:
            seq = list(seq)
            rng.shuffle(seq)
            sh.append(seq)
        vals.append(persistence(sh)[0])
    return float(np.mean(vals))


sd = shuffled([t["codes"] for t in T])
sa_ = shuffled([a["units"] for a in A])
pa = persistence([a["units"] for a in A])[0]
say(f"  With unit order shuffled inside each turn/answer: debates {sd:.3f} (observed {p_deb[0]:.3f}), "
    f"answers {sa_:.3f} (observed {pa:.3f})")
rows.append(["debate turns, order shuffled", r3(sd), "", ""])
rows.append(["all answers, order shuffled", r3(sa_), "", ""])
write_csv("explore_persistence.csv", rows, ["set", "next_unit_repeats_frame", "frames_per_framed_unit", "pairs"])

# ------------------------------------------------------------------ 4. Leave one debater out
say()
say("4. Leave one debater out of the baseline")
rows = []
for spk in sorted({u["speaker"] for u in sent}):
    Bx = Baseline(counts_of(u["codes"] for u in sent if u["speaker"] != spk))
    mm = {}
    for m in MODELS:
        for cond in ("C1", "C2"):
            mm[m, cond] = float(np.mean([entropy(a["counts"]) - Bx(a["n"]) for a in A
                                         if a["model"] == m and a["condition"] == cond]))
    c1 = np.array([mm[m, "C1"] for m in MODELS])
    c2 = np.array([mm[m, "C2"] for m in MODELS])
    t1 = stats.ttest_1samp(c1, 0, alternative="less")
    t2 = stats.ttest_rel(c2, c1, alternative="greater")
    rows.append([spk, r3(c1.mean()), int((c1 < 0).sum()), round(t1.pvalue, 4),
                 r3((c2 - c1).mean()), int((c2 > c1).sum()), round(t2.pvalue, 4)])
    say(f"  without {spk:22s} C1 {c1.mean():+.3f} ({(c1 < 0).sum()}/6 below 0, p = {t1.pvalue:.4f})   "
        f"C2-C1 {(c2 - c1).mean():+.3f} ({(c2 > c1).sum()}/6 up, p = {t2.pvalue:.4f})")
write_csv("explore_leave_one_out.csv", rows, ["debater_left_out", "C1_mean", "C1_below_0", "H1_p",
                                              "C2_minus_C1", "C2_up", "H2_p"])

# ------------------------------------------------------------------ 5. Bootstrap intervals
say()
say("5. Bootstrap 95% intervals for each model score (answers resampled, 4,000 draws)")
rng = np.random.default_rng(SEED)
rows = []
for cond in ("C1", "C2", "C3"):
    for m in MODELS:
        v = np.array([a["S"] for a in A if a["model"] == m and a["condition"] == cond])
        bs = np.array([rng.choice(v, len(v), replace=True).mean() for _ in range(DRAWS)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append([MODEL_NAME[m], cond, len(v), r3(v.mean()), r3(lo), r3(hi)])
        say(f"  {cond} {MODEL_NAME[m]:20s} {v.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  ({len(v)} answers)")
# interval for the C1 mean over models, resampling answers within each model
bs = []
for _ in range(DRAWS):
    vals = []
    for m in MODELS:
        v = np.array([a["S"] for a in A if a["model"] == m and a["condition"] == "C1"])
        vals.append(rng.choice(v, len(v), replace=True).mean())
    bs.append(np.mean(vals))
lo, hi = np.percentile(bs, [2.5, 97.5])
rows.append(["mean of models", "C1", "", r3(float(np.mean(bs))), r3(lo), r3(hi)])
say(f"  C1 mean of the six models: [{lo:+.3f}, {hi:+.3f}]")
write_csv("explore_bootstrap.csv", rows, ["model", "condition", "answers", "S_mean", "ci_low", "ci_high"])

with open(os.path.join(OUT, "explore_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")

# ------------------------------------------------------------------ figure for 1
try:
    import pandas as pd
    from plotnine import (aes, element_blank, geom_hline, geom_point, ggplot, labs, scale_color_manual,
                          scale_x_log10, theme, theme_bw)
    d = pd.DataFrame({"n": n, "S": s, "condition": [a["condition"] for a in A]})
    dt = pd.DataFrame({"n": tn, "S": ts, "condition": "debate turns"})
    d = pd.concat([d, dt])
    cols = {"C1": "#cbb8e3", "C2": "#9a75c6", "C3": "#4b2d73", "C4": "#999999", "debate turns": "#41a79b"}
    p = (ggplot(d, aes("n", "S", color="condition")) + geom_hline(yintercept=0, linetype="dashed", color="#555555")
         + geom_point(size=1.4, alpha=0.8) + scale_x_log10() + scale_color_manual(values=cols)
         + labs(x="Frame mentions (log scale)", y="Plurality score S", color="")
         + theme_bw(base_size=8) + theme(panel_grid_minor=element_blank(), figure_size=(4, 2.8)))
    fig = os.path.join(os.path.dirname(OUT), "figures")
    p.save(os.path.join(fig, "explore_length.pdf"), verbose=False)
    p.save(os.path.join(fig, "explore_length.png"), dpi=300, verbose=False)
except ImportError:
    pass
