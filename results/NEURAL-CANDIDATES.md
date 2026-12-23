# Exploratory neural pipelines

The original corrected RMCA-DBN pipeline (`model/evaluation.py`) is unchanged.
This experiment evaluates three neural alternatives using the same grouped
training and validation rows and three seeds (42, 43, 44), with all eight
features. Quantile edges and one-hot encoders are learned on training only.
All candidates use BCE, AdamW, validation AP early stopping and a
validation-F1 threshold. No test data was scored or used to select candidates.

| Model | Validation accuracy | Recall | F1 | ROC-AUC | AP | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Existing RMCA-DBN | 96.894% | .664 | .7850 | .9664 | .8535 | .02764 |
| Spline interaction net | 96.902% | .661 | .7848 | .9722 | .8641 | .02530 |
| Quantile residual net | 96.902% | .667 | .7863 | .9732 | .8649 | .02517 |
| Gated quantile residual net | 96.920% | .660 | .7855 | .9731 | .8650 | .02532 |

The quantile residual network is the most balanced candidate: its higher
validation AUC and AP accompany a small F1 improvement and lower Brier loss.
The gated variant has the highest AP, but the difference is negligible and
its recall is lower. These exploratory validation results are not an unbiased
estimate of generalization; the validation partition also determines stopping
and thresholds. The historical test split has already been evaluated in the
original research, so a genuinely unseen external cohort is needed to confirm
an architectural improvement. Do not replace the existing test metrics with
these numbers or interpret higher accuracy as clinical validity.

The numerical encoding is motivated by [On Embeddings for Numerical Features
in Tabular Deep Learning](https://arxiv.org/abs/2203.05556). The candidates are
custom compact networks, not an exact reproduction of that paper or a novel
state-of-the-art method.

Reproduce:

```sh
python -m model.neural_candidates path/to/diabetes_prediction_dataset.csv --epochs 30
```

Exact per-seed values are in `neural-candidates.json`.
