# Corrected experiment: December 2026

## Design

The original row-wise split had 1,090 test feature vectors also seen in training (1,066 exact full rows). The revised experiment normalizes category spelling, removes 3,854 exact duplicate rows, and groups identical non-laboratory feature vectors before splitting. This stricter grouping also prevents exact input overlap when the lab fields are withheld. Conflicting labels are kept together, not resolved arbitrarily. The 96,146 remaining rows are split into 68,903 training, 7,640 validation, and 19,603 test rows, with positive fractions of 8.82%, 8.55%, and 8.92% respectively.

All models receive the same training, validation and test rows for both feature sets. One-hot encoding and scaling are fitted on training only; no synthetic samples are generated. Training uses natural class prevalence. The dense feature network uses 256/128 hidden units and a 128-dimensional embedding. The attention version adds residual sigmoid gating and layer normalization. The RBM ablation adds three greedy Bernoulli RBMs (128/64/32) with clipped min-max input scaling. Both dense feature networks use a supervised sigmoid head during representation learning, before fitting the final logistic regression head. Neural training uses up to 20 epochs with validation average precision early stopping; RBMs use 10 iterations apiece. Logistic C is selected on validation AP; thresholds are selected on validation F1. Gradient boosting is a fixed 150-iteration baseline, not exhaustively tuned. Three training seeds (42, 43, 44) use the same split, so the standard deviations measure initialization variability, not external/cohort uncertainty.

## Full feature set (means of three seeds)

| Model | Accuracy | Recall | F1 | ROC-AUC | AP | AP std |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 95.90% | .650 | .739 | .964 | .829 | .0000 |
| Histogram gradient boosting | 97.10% | .696 | .811 | .980 | .892 | .0000 |
| Dense + LR | 97.10% | .696 | .811 | .978 | .887 | .0003 |
| Dense + DBN + LR | 97.10% | .692 | .810 | .977 | .887 | .0006 |
| RMCA + LR | 97.13% | .699 | .813 | .977 | .887 | .0003 |
| RMCA + DBN + LR | 97.10% | .701 | .812 | .976 | .885 | .0006 |

## Without HbA1c and blood glucose

| Model | Accuracy | Recall | F1 | ROC-AUC | AP | AP std |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 83.41% | .593 | .389 | .831 | .331 | .0000 |
| Histogram gradient boosting | 85.51% | .524 | .392 | .831 | .339 | .0000 |
| Dense + LR | 85.15% | .559 | .402 | .835 | .344 | .0047 |
| Dense + DBN + LR | 84.84% | .564 | .399 | .834 | .339 | .0033 |
| RMCA + LR | 84.84% | .565 | .400 | .835 | .346 | .0010 |
| RMCA + DBN + LR | 84.66% | .551 | .391 | .832 | .340 | .0063 |

The full architecture does not demonstrate a meaningful advantage over simpler models in this experiment. Gradient boosting leads in full-feature AP and ROC-AUC, while attention-only has slightly higher mean F1. The full RMCA-DBN has similar F1 but a lower AP than gradient boosting. Removing lab measurements substantially reduces predictive performance. This is retrospective classification; the data has no known future outcome timeline or patient identifiers. Grouped feature disjointness is not proof of patient independence. The dataset was used in earlier experiments, so results do not establish external generalization, clinical suitability, or statistically significant superiority.

`retrained/metrics.json` contains exact per-seed metrics, validation thresholds, confusion matrices and aggregate statistics. Only numerical metrics are versioned; model weights and data are generated locally. The original notebook, plots, and uncorrected metrics are accessible in Git history at `9db57c2`.

## References

- https://scikit-learn.org/stable/common_pitfalls.html
- https://scikit-learn.org/stable/modules/cross_validation.html
- https://scikit-learn.org/stable/modules/neural_networks_unsupervised.html
- https://imbalanced-learn.org/stable/common_pitfalls.html
