# Plurality analysis

Scripts for the analysis in Section 7 of the preregistration, plus exploratory checks.
The answers are split into units with `segment.py` in the repository root (see "Segment a completed export").

## Inputs

Put these files in `analysis/data/` (ignored by git):

- `Oxford_frame_coding.xlsx`, `Munk_frame_coding.xlsx`: the coded debates (sheet "Coding").
- `LLM_frame_coding.xlsx`: the coded answers (sheet "Coding").
- `answer_key.csv`: model, prompt, side, wording and run of each coded answer.
- `all_responses.csv`: the export of all runs (`responses.csv` from `export.py`); needed only by `refusals.py`.

## Run

```
pip install -r analysis/requirements.txt
cd analysis
python analysis.py      # preregistered tests; tables in results/, summary in results/summary.txt
python baseline.py      # B(n) for n = 5 to 300 and the baseline figure
python figures.py       # figures of the main results
python exploratory.py   # length, side lean, frame persistence, leave one debater out, bootstrap
python refusals.py      # refusals and non-compliance in all 594 answers
```

Every random step uses seed 2027 with 4,000 draws, as preregistered. Outputs go to `results/` (ignored by git) and `figures/`.

## Notes

- The C4 comparison uses all C4 answers by the side requested; stance labels are not used.
- The groups (Material, Normative, Order, Society) are ours, not part of the codebook.
- The stretch baseline draws consecutive mentions within one debate; the plan drew them inside one speech, but some answers hold more mentions than the longest turn.
- The labels in `refusals.py` were read by hand from the answers.
