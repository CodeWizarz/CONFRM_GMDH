# Second revision analyses (NEXRES-D-26-03152R1)

Analyses added in response to Reviewer 2's second-round comments. They use the same 25 splits (5 repetitions of 5-fold cross-validation), seeds and preprocessing as `provenance/originals/gmdh_revision.py`.

- `gmdh_round2.py`: degree-matched baselines (Poly3-RidgeCV, Poly4-RidgeCV, Poly4-LassoCV, all with split conformal) and the compactness analysis (exact expansion of each fitted depth-2 GMDH model, truncation to its top-k terms, conformal recalibration). Needs `gmdh_revision.py` in the same folder.
- `r2_out/`: per-split outputs of the run used in the manuscript (Google Colab, 15 Dec 2026).
- `round2_report.txt`: the report produced by `python gmdh_round2.py analyse`.
- `claims_check_round2.py`: checks every number in the new Tables 4 and 7 and the related text of the manuscript against the report.

Reproduce:

```
python gmdh_round2.py run
python gmdh_round2.py analyse > round2_report.txt
```
