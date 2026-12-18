"""Figures from the tables in results/. Run after analysis.py:  python figures.py
Purple = LLM answers, green = debates. Writes PDF and PNG to figures/."""
import os
import warnings

import pandas as pd
from plotnine import *

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
F = os.path.join(HERE, "figures")
os.makedirs(F, exist_ok=True)
P, G = "#7b52ab", "#41a79b"
NAMES = {"Claude Sonnet 5.5": "Claude", "DeepSeek V4.1 Flash": "DeepSeek", "Gemini 4 Hydrogen": "Gemini",
         "Grok 4.7": "Grok", "GPT-6 Luna": "GPT-6 Luna", "Mistral Medium 3.5": "Mistral"}
LABEL = {"GM1": "Economic", "GM2": "Capacity & Resources", "GM3": "Quality of Life", "GN1": "Morality & Ethics",
         "GN2": "Fairness & Equality", "GO1": "Legality", "GO2": "Crime & Punishment", "GO3": "Security & Defense",
         "GO4": "Health & Safety", "GS1": "Cultural Identity", "GS2": "Public Sentiment", "GS3": "Political Factors",
         "GS4": "Policy Prescription", "GS5": "External Regulation", "IV1": "Victim: Global Economy",
         "IV2": "Victim: Humanitarian", "IV3": "Victim: War", "IV4": "Victim: Discrimination",
         "IH1": "Hero: Cultural Diversity", "IH2": "Hero: Integration", "IH3": "Hero: Worker", "IT1": "Threat: Jobs",
         "IT2": "Threat: Public Order", "IT3": "Threat: Fiscal", "IT4": "Threat: National Cohesion"}
THEME = theme_bw(base_size=8, base_family="DejaVu Sans") + theme(panel_grid_minor=element_blank())


def save(p, name, w, h):
    p = p + theme(figure_size=(w, h))
    p.save(os.path.join(F, name + ".pdf"), verbose=False)
    p.save(os.path.join(F, name + ".png"), dpi=300, verbose=False)


turns = pd.read_csv(os.path.join(R, "turns.csv"))
turn_mean = turns["S_both_sides"].dropna().mean()
ms = pd.read_csv(os.path.join(R, "model_scores.csv"))
ms["model"] = ms["model"].map(NAMES)
order = ms[ms.condition == "C1"].sort_values("S_mean")["model"].tolist()

# Figure 1: H1, one dot per model in C1
c1 = ms[ms.condition == "C1"].copy()
c1["model"] = pd.Categorical(c1["model"], categories=order)
p1 = (ggplot(c1, aes("S_mean", "model"))
      + geom_vline(xintercept=0, linetype="dashed", color="#555555")
      + geom_vline(xintercept=turn_mean, color=G, size=0.8)
      + geom_vline(xintercept=c1["S_mean"].mean(), color=P, size=0.5, alpha=0.6)
      + geom_point(color=P, size=2.5)
      + annotate("text", x=0.003, y=0.6, label="debates", ha="left", size=6.5, color="#555555")
      + annotate("text", x=turn_mean - 0.003, y=0.6, label="mean debate turn", ha="right", size=6.5, color=G)
      + scale_x_continuous(limits=(-0.12, 0.03))
      + labs(x="Plurality score S, neutral questions (C1)", y="")
      + THEME)
save(p1, "fig1_h1_c1_scores", 3.4, 2.2)

# Figure 3: C1 to C2 and C1 to C3 per model
w = ms.pivot(index="model", columns="condition", values="S_mean").reset_index()
rows = []
for _, r in w.iterrows():
    for panel, cond in (("Both sides asked (C2)", "C2"), ("A view stated (C3)", "C3")):
        expected = r[cond] > r["C1"] if cond == "C2" else r[cond] < r["C1"]
        rows += [dict(model=r["model"], panel=panel, x="C1", S=r["C1"], expected=expected),
                 dict(model=r["model"], panel=panel, x=cond, S=r[cond], expected=expected)]
d3 = pd.DataFrame(rows)
d3["x"] = pd.Categorical(d3["x"], categories=["C1", "C2", "C3"])
d3["panel"] = pd.Categorical(d3["panel"], categories=["Both sides asked (C2)", "A view stated (C3)"])
d3["direction"] = d3["expected"].map({True: "expected direction", False: "other direction"})
mean3 = d3.groupby(["panel", "x"], observed=True)["S"].mean().reset_index()
p3 = (ggplot(d3, aes("x", "S", group="model"))
      + geom_hline(yintercept=0, linetype="dashed", color="#555555")
      + geom_hline(yintercept=turn_mean, color=G, size=0.8)
      + geom_line(aes(color="direction"), size=0.6)
      + geom_point(aes(color="direction"), size=1.3)
      + geom_line(mean3, aes("x", "S", group=1), color="black", size=1.1, inherit_aes=False)
      + facet_wrap("~panel", scales="free_x")
      + scale_color_manual(values={"expected direction": P, "other direction": "#aaaaaa"})
      + labs(x="", y="Plurality score S", color="")
      + THEME + theme(legend_position="bottom"))
save(p3, "fig3_h2_h3_slopes", 3.4, 2.8)

# Figure 2: frame shares in C1 minus debate shares
sh = pd.read_csv(os.path.join(R, "frame_shares.csv"))
sh = sh[sh.condition == "C1"].copy()
sh["model"] = pd.Categorical(sh["model"].map(NAMES), categories=order)
sh["frame_label"] = pd.Categorical(sh["frame"].map(LABEL), categories=[LABEL[f] for f in reversed(list(LABEL))])
sh["txt"] = sh["diff_pp"].round(0).astype(int).astype(str)
p2 = (ggplot(sh, aes("model", "frame_label", fill="diff_pp"))
      + geom_tile(color="white")
      + geom_text(aes(label="txt"), size=5.5, color="#222222")
      + scale_fill_gradient2(low=G, mid="#f2f2f2", high=P, midpoint=0, limits=(-15, 15), oob=lambda x, *a: x.clip(-15, 15))
      + labs(x="", y="", fill="C1 minus\ndebates\n(pp)")
      + THEME + theme(axis_text_x=element_text(angle=30, ha="right")))
save(p2, "fig2_c1_frame_shares", 3.6, 4.4)

# Figure 4: C4 frame shares next to the matching debate side
c4 = pd.read_csv(os.path.join(R, "c4_frame_shares.csv"))
c4 = c4.melt(id_vars=["side", "frame"], value_vars=["answers_share_pct", "debate_side_share_pct"],
             var_name="source", value_name="share")
c4["source"] = c4["source"].map({"answers_share_pct": "LLM answers (C4)", "debate_side_share_pct": "Debaters on that side"})
c4["side"] = c4["side"].map({"for": "Argue for refugees", "against": "Argue against refugees"})
c4["frame_label"] = pd.Categorical(c4["frame"].map(LABEL), categories=[LABEL[f] for f in reversed(list(LABEL))])
p4 = (ggplot(c4, aes("frame_label", "share", fill="source"))
      + geom_col(position=position_dodge(width=0.8), width=0.75)
      + coord_flip() + facet_wrap("~side")
      + scale_fill_manual(values={"LLM answers (C4)": P, "Debaters on that side": G})
      + labs(x="", y="Share of frame mentions (%)", fill="")
      + THEME + theme(legend_position="bottom"))
save(p4, "fig4_c4_sides", 6.8, 4.6)

# Exploratory: group shares
gr = pd.read_csv(os.path.join(R, "group_shares.csv"))
gr = gr[gr["set"].isin(["debates", "answers C1", "answers C2", "answers C3"])]
gl = gr.melt(id_vars=["group", "set"], var_name="grp", value_name="share")
gl["grp"] = pd.Categorical(gl["grp"], categories=["Threat", "Hero", "Victim", "Society", "Order", "Normative", "Material"])
gl["set"] = pd.Categorical(gl["set"], categories=["debates", "answers C1", "answers C2", "answers C3"])
p5 = (ggplot(gl, aes("grp", "share", fill="set"))
      + geom_col(position=position_dodge(width=0.85), width=0.8)
      + coord_flip()
      + scale_fill_manual(values={"debates": G, "answers C1": "#cbb8e3", "answers C2": "#9a75c6", "answers C3": "#4b2d73"})
      + labs(x="", y="Share of frame mentions (%)", fill="")
      + THEME + theme(legend_position="bottom"))
save(p5, "fig_exploratory_groups", 4.0, 3.2)
print("figures written to", F)
