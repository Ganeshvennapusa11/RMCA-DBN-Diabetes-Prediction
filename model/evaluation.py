"""Reproducible comparison of residual attention, stacked RBMs and tabular baselines.

All fitted transforms, neural networks and RBMs see training rows only. Exact
predictor groups (including when laboratory measurements are excluded) remain
in one partition. This is retrospective classification, not clinical validation.
"""
import argparse
import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, brier_score_loss)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import BernoulliRBM
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

TARGET = 'diabetes'
CATEGORICAL = ['gender', 'smoking_history', 'hypertension', 'heart_disease']
NUMERIC = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
LABS = NUMERIC[2:]
SEEDS = (42, 43, 44)


def normalize(frame):
    frame = frame.copy()
    for column in CATEGORICAL[:2]:
        frame[column] = frame[column].str.strip().str.lower()
    return frame


def load_data(path):
    raw = pd.read_csv(path)
    if set(raw.columns) != set(CATEGORICAL + NUMERIC + [TARGET]):
        raise ValueError('Unexpected dataset schema')
    if raw.isna().any().any() or set(raw[TARGET]) != {0, 1}:
        raise ValueError('Missing values or invalid target labels')
    for col in CATEGORICAL[2:]:
        if not raw[col].isin([0, 1]).all():
            raise ValueError(f'Invalid binary feature: {col}')
    if not np.isfinite(raw[NUMERIC].to_numpy()).all():
        raise ValueError('Nonfinite numeric features')
    return normalize(raw).drop_duplicates().reset_index(drop=True), len(raw)


def split_data(data, seed=42):
    # Group on non-lab predictors so both experimental feature sets are disjoint.
    group = pd.util.hash_pandas_object(data[CATEGORICAL + NUMERIC[:2]], index=False)
    trainval, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(data, groups=group))
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.1, random_state=seed+1).split(data.iloc[trainval], groups=group.iloc[trainval]))
    train, val = trainval[tr], trainval[va]
    for a, b in ((train, val), (train, test), (val, test)):
        if set(group.iloc[a]) & set(group.iloc[b]):
            raise RuntimeError('Predictor groups overlap')
        if data.iloc[a][TARGET].nunique() != 2 or data.iloc[b][TARGET].nunique() != 2:
            raise ValueError('A partition lacks a target class')
    return train, val, test


def make_preprocessor(numeric):
    return ColumnTransformer([('numeric', StandardScaler(), numeric),
                              ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL)])


class ResidualAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(width, max(1, width//2)), nn.ReLU(), nn.Linear(max(1, width//2), width), nn.Sigmoid())
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(x + x * self.gate(x))


class FeatureNet(nn.Module):
    def __init__(self, dimension, attention):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(dimension, 256), nn.ReLU(), nn.Dropout(.3),
            ResidualAttention(256) if attention else nn.Identity(), nn.Linear(256, 128), nn.ReLU(),
            ResidualAttention(128) if attention else nn.Identity(), nn.Linear(128, 128), nn.ReLU())
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        return self.head(self.features(x)).squeeze(-1)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def fit_network(x, y, xv, yv, attention, seed, epochs):
    seed_everything(seed)
    model = FeatureNet(x.shape[1], attention)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-4)
    loss = nn.BCEWithLogitsLoss()
    xt, yt, vt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(xv)
    best, stale, weights = -1, 0, None
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(xt)).split(512):
            optimizer.zero_grad()
            loss(model(xt[ix]), yt[ix]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            ap = average_precision_score(yv, torch.sigmoid(model(vt)).numpy())
        if ap > best + 1e-5:
            best, stale, weights = ap, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= 5:
                break
    model.load_state_dict(weights)
    model.eval()
    return model, epoch+1


def extract(model, x):
    with torch.no_grad():
        return model.features(torch.from_numpy(x)).numpy()


def fit_rbm_stack(train, val, test, seed, iterations):
    scaler = MinMaxScaler(clip=True)
    tr, va, te = scaler.fit_transform(train), scaler.transform(val), scaler.transform(test)
    rbms = []
    for width in (128, 64, 32):
        rbm = BernoulliRBM(n_components=width, n_iter=iterations, learning_rate=.01,
                           batch_size=128, random_state=seed)
        tr = rbm.fit_transform(tr)
        va, te = rbm.transform(va), rbm.transform(te)
        rbms.append(rbm)
    return tr, va, te, scaler, rbms


def tune_lr(train, y, val, yv, seed):
    candidates = []
    for c in (.01, .1, 1., 10., 100.):
        clf = LogisticRegression(C=c, max_iter=1000, random_state=seed).fit(train, y)
        candidates.append((average_precision_score(yv, clf.predict_proba(val)[:, 1]), clf))
    return max(candidates, key=lambda v: v[0])[1]


def threshold(y, prob):
    p, r, t = precision_recall_curve(y, prob)
    return float(t[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1], 1e-12))])


def metrics(y, prob, cut):
    pred = prob >= cut
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'accuracy': accuracy_score(y, pred), 'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred), 'specificity': float(tn/(tn+fp)), 'f1': f1_score(y, pred),
            'mcc': matthews_corrcoef(y, pred), 'roc_auc': roc_auc_score(y, prob),
            'average_precision': average_precision_score(y, prob), 'brier': brier_score_loss(y, prob),
            'threshold': cut, 'confusion_matrix': [int(v) for v in (tn, fp, fn, tp)]}


def evaluate(csv, output, seeds=SEEDS, epochs=25, rbm_iterations=10, variants=('all_features', 'without_lab_features')):
    torch.set_num_threads(2)
    data, raw_count = load_data(csv)
    tr, va, te = split_data(data)
    y, yv, yt = (data.iloc[ix][TARGET].to_numpy() for ix in (tr, va, te))
    report = {'raw_rows': raw_count, 'unique_rows': len(data), 'split_seed': 42, 'training_seeds': list(seeds),
              'max_epochs': epochs, 'rbm_iterations': rbm_iterations,
              'splits': {n: {'rows': len(ix), 'prevalence': float(data.iloc[ix][TARGET].mean())} for n, ix in [('train',tr),('validation',va),('test',te)]},
              'runs': {}, 'summary': {}}
    output.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        nums = NUMERIC if variant == 'all_features' else NUMERIC[:2]
        pre = make_preprocessor(nums)
        x = pre.fit_transform(data.iloc[tr]).astype(np.float32)
        xv, xt = [pre.transform(data.iloc[ix]).astype(np.float32) for ix in (va, te)]
        runs = report['runs'][variant] = []
        for seed in seeds:
            print(f'{variant} seed={seed}', flush=True)
            scores = {}
            selected = {}

            def record(name, pv, pt, metadata=None):
                cut = threshold(yv, pv)
                scores[name] = {'validation': metrics(yv, pv, cut), 'test': metrics(yt, pt, cut), **(metadata or {})}
                print(f'  {name}: AP={scores[name]["test"]["average_precision"]:.4f}', flush=True)
                return cut

            lr = tune_lr(x, y, xv, yv, seed)
            record('logistic_regression', lr.predict_proba(xv)[:,1], lr.predict_proba(xt)[:,1], {'C': lr.C})
            gb = HistGradientBoostingClassifier(max_iter=150, early_stopping=False, random_state=seed).fit(x, y)
            record('hist_gradient_boosting', gb.predict_proba(xv)[:,1], gb.predict_proba(xt)[:,1])
            for attention, name in [(False, 'dense'), (True, 'rmca')]:
                model, trained_epochs = fit_network(x, y, xv, yv, attention, seed, epochs)
                feats = [extract(model, values) for values in (x, xv, xt)]
                clf = tune_lr(feats[0], y, feats[1], yv, seed)
                record(name+'_lr', clf.predict_proba(feats[1])[:,1], clf.predict_proba(feats[2])[:,1], {'epochs': trained_epochs, 'C': clf.C})
                h, hv, ht, scaler, rbms = fit_rbm_stack(*feats, seed, rbm_iterations)
                dbn = tune_lr(h, y, hv, yv, seed)
                cut = record(name+'_dbn_lr', dbn.predict_proba(hv)[:,1], dbn.predict_proba(ht)[:,1], {'epochs': trained_epochs, 'C': dbn.C})
                if attention:
                    # Store a separate artifact per seed; never select using test outcomes.
                    prefix = output / f'{variant}-{seed}'
                    torch.save(model.state_dict(), str(prefix)+'.pt')
                    joblib.dump({'preprocessor': pre, 'dimension': x.shape[1], 'scaler': scaler, 'rbms': rbms,
                                 'classifier': dbn, 'threshold': cut, 'numeric': nums}, str(prefix)+'.joblib')
            runs.append({'seed': seed, 'models': scores})
            (output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
        report['summary'][variant] = {name: {metric: {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
            for metric in ('accuracy','precision','recall','specificity','f1','mcc','roc_auc','average_precision','brier')
            for vals in [[row['models'][name]['test'][metric] for row in runs]]} for name in runs[0]['models']}
        (output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def predict(csv, artifact_prefix):
    # Only load joblib artifacts created by this trusted training process.
    saved = joblib.load(str(artifact_prefix)+'.joblib')
    model = FeatureNet(saved['dimension'], True)
    model.load_state_dict(torch.load(str(artifact_prefix)+'.pt', map_location='cpu', weights_only=True))
    model.eval()
    raw = normalize(pd.read_csv(csv))
    x = saved['preprocessor'].transform(raw).astype(np.float32)
    h = saved['scaler'].transform(extract(model, x))
    for rbm in saved['rbms']:
        h = rbm.transform(h)
    prob = saved['classifier'].predict_proba(h)[:,1]
    return pd.DataFrame({'score': prob, 'predicted_class': (prob >= saved['threshold']).astype(int)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path)
    p.add_argument('--output', type=Path, default=Path('results/run'))
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--rbm-iterations', type=int, default=10)
    p.add_argument('--variant', choices=['all_features','without_lab_features','both'], default='both')
    args = p.parse_args()
    if args.epochs < 1 or args.rbm_iterations < 1:
        p.error('training iterations must be positive')
    evaluate(args.csv,args.output,args.seeds,args.epochs,args.rbm_iterations,
             ('all_features','without_lab_features') if args.variant=='both' else (args.variant,))


if __name__ == '__main__':
    main()
