# RMCA-DBN: Retrospective Diabetes Classification

Experimental comparison of a residual feature-channel attention network,
greedy stacked Bernoulli RBMs (128, 64, 32), and logistic regression against
simple tabular baselines. This is not a prospective risk model or a clinical
diagnostic tool. The prior 96.83% result and ablation figures are legacy
results with methodological limitations, available in commit `9db57c2`.

## Dataset

[Kaggle Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset): 100,000 labeled rows, 8 predictors. Download the CSV separately. No patient-level identifier or longitudinal outcome date is available.

## Run the corrected experiment

```sh
pip install -r requirements.txt
python model/rmca_dbn.py path/to/diabetes_prediction_dataset.csv --output results/retrained --seeds 42 43 44 --epochs 20 --rbm-iterations 10
python -m unittest model.test_evaluation
```

The notebook invokes this same pipeline (install Jupyter separately).
On CPU, all twelve network fits and RBM ablations may take several minutes.
`results/retrained/metrics.json` contains per-seed results and aggregate
means/std. See [protocol and results](results/RETRAINING.md).

## Evaluation design

- Normalize inconsistent category spelling and remove exact duplicate rows.
- Split using groups of identical non-lab features so neither feature set
  shares identical predictor vectors across partitions. Keep natural class
  prevalence in all partitions; no synthetic samples or test fitting.
- Fit categorical one-hot encoding and continuous scaling on training only.
- Train dense and gated-residual neural feature extractors with validation
  average-precision early stopping. Fit bounded-input Bernoulli RBMs on
  training embeddings, then select logistic regularization by validation AP.
- Select F1 thresholds on validation only. Report accuracy, precision,
  sensitivity, specificity, F1, MCC, ROC-AUC, average precision, Brier score
  and confusion matrices on a shared internal holdout. Report variability
  across three neural initialization seeds (not independent test cohorts).
- Repeat the experiment without HbA1c and blood glucose to expose dependence
  on diagnostic lab measurements. This does not establish future risk.

## Inference

The run saves a PyTorch state dictionary and fitted sklearn artifacts for
each full RMCA-DBN model, including thresholds and preprocessing. To load
artifacts you created yourself:

```python
from model.evaluation import predict
print(predict('new_samples.csv', 'results/retrained/all_features-42'))
```

Input CSV columns: gender, age, hypertension, heart_disease, smoking_history,
bmi, HbA1c_level, blood_glucose_level. Use only trusted local joblib files;
never deserialize untrusted artifacts. Output scores are classification
scores, not calibrated clinical risks.

## Limitations

The dataset has previously been used for experiments, so the corrected holdout
is internal rather than a genuinely independent external validation cohort.
Group-disjoint features reduce duplicate leakage but cannot establish patient
independence. The full-feature version uses lab measurements that contribute
to diabetes diagnosis; the label-generation process is not documented.
No claim of novelty, state-of-the-art superiority or clinical suitability is made.

The original model used TensorFlow/Keras. The corrected implementation uses
PyTorch for the same dense/residual gating architecture, with scikit-learn
RBMs and logistic regression. The old plots are historical artifacts.
