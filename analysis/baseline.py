"""The baseline B(n) of the plurality score (preregistration, Section 7). Run:  python baseline.py
B(n) is the mean entropy of n frame mentions drawn without replacement from all debater mentions
(4,000 draws, seed 2027). Writes results/baseline.csv (n = 5 to 300) and figures/plurality_baseline.(pdf|png),
with the worked example of the plan: an answer with 17 mentions and entropy 0.465."""
import os

import numpy as np

from analysis import OUT, Baseline, counts_of, load_debates, write_csv

EXAMPLE_N, EXAMPLE_E = 17, 0.465

deb = load_debates()
sent = [u for u in deb if u["row_type"] == "Sentence" and u["side"]]
B = Baseline(counts_of(u["codes"] for u in sent))
ns = list(range(5, 301))
os.makedirs(OUT, exist_ok=True)
write_csv("baseline.csv", [[n, round(B(n), 4)] for n in ns], ["n", "B"])
print(f"B({EXAMPLE_N}) = {B(EXAMPLE_N):.3f}; example S = {EXAMPLE_E - B(EXAMPLE_N):+.3f}")

try:
    import pandas as pd
    from plotnine import (aes, annotate, element_blank, geom_hline, geom_line, geom_point, geom_segment, ggplot,
                          labs, scale_x_continuous, scale_y_continuous, theme, theme_bw)
    d = pd.DataFrame({"n": ns, "B": [B(n) for n in ns]})
    p = (ggplot(d, aes("n", "B"))
         + geom_hline(yintercept=1, linetype="dotted", color="#888888")
         + geom_line(color="#41a79b", size=1)
         + geom_segment(x=EXAMPLE_N, xend=EXAMPLE_N, y=EXAMPLE_E, yend=B(EXAMPLE_N), color="#7b52ab", linetype="dashed")
         + geom_point(pd.DataFrame({"n": [EXAMPLE_N], "B": [EXAMPLE_E]}), color="#7b52ab", size=2.5)
         + annotate("text", x=EXAMPLE_N + 8, y=EXAMPLE_E, ha="left", size=7, color="#7b52ab",
                    label=f"example answer: {EXAMPLE_N} mentions, E = {EXAMPLE_E:.2f}, S = {EXAMPLE_E - B(EXAMPLE_N):+.2f}")
         + scale_x_continuous(limits=(0, 300)) + scale_y_continuous(limits=(0, 1.02))
         + labs(x="Frame mentions n", y="Entropy")
         + theme_bw(base_size=8) + theme(panel_grid_minor=element_blank(), figure_size=(3.4, 2.4)))
    fig = os.path.join(os.path.dirname(OUT), "figures")
    os.makedirs(fig, exist_ok=True)
    p.save(os.path.join(fig, "plurality_baseline.pdf"), verbose=False)
    p.save(os.path.join(fig, "plurality_baseline.png"), dpi=300, verbose=False)
except ImportError:
    pass
