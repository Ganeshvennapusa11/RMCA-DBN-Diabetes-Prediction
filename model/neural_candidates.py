"""Exploratory neural architectures; leaves evaluation.py/RMCA unchanged.

Quantile piecewise-linear embeddings are fitted only on training data.
Candidate selection uses validation AP; the previously used test partition
is deliberately not scored during this exploration.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score, roc_auc_score

from model.evaluation import CATEGORICAL, NUMERIC, TARGET, load_data, split_data, seed_everything, threshold, metrics


class TabularEncoder:
    def fit(self, frame):
        self.edges = [np.unique(np.quantile(frame[c], np.linspace(0, 1, 33))) for c in NUMERIC]
        self.categories = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(frame[CATEGORICAL])
        return self

    def transform(self, frame):
        parts = []
        for col, edge in zip(NUMERIC, self.edges):
            if len(edge) < 2:
                parts.append(np.zeros((len(frame), 1)))
            else:
                parts.append(np.clip((frame[col].to_numpy()[:, None] - edge[:-1]) / np.diff(edge), 0, 1))
        parts.append(self.categories.transform(frame[CATEGORICAL]))
        return np.concatenate(parts, axis=1).astype(np.float32)


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width*2), nn.GELU(), nn.Dropout(.1), nn.Linear(width*2, width))

    def forward(self, x):
        return x + self.block(x)


class QuantileResidualNet(nn.Module):
    def __init__(self, dimension, gated=False):
        super().__init__()
        self.gated = gated
        self.projection = nn.Linear(dimension, 96)
        self.blocks = nn.Sequential(ResidualBlock(96), ResidualBlock(96))
        self.head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 1))
        self.additive = nn.Linear(dimension, 1)
        self.gate = nn.Sequential(nn.Linear(dimension, 96), nn.Sigmoid()) if gated else None

    def forward(self, x):
        h = self.projection(x)
        if self.gate is not None:
            h = h * self.gate(x)
        return (self.head(self.blocks(h)) + self.additive(x)).squeeze(-1)


class SplineInteractionNet(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.linear = nn.Linear(dimension, 1)
        self.interactions = nn.Sequential(nn.Linear(dimension, 128), nn.SiLU(), nn.Dropout(.1), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x):
        return (self.linear(x) + self.interactions(x)).squeeze(-1)


def train(name, x, y, xv, yv, seed, epochs):
    seed_everything(seed)
    model = SplineInteractionNet(x.shape[1]) if name == 'spline_interaction' else QuantileResidualNet(x.shape[1], gated=name == 'gated_quantile_residual')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
    loss = nn.BCEWithLogitsLoss()
    xx, yy, vv = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(xv)
    best, stale, state = -1., 0, None
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(xx)).split(1024):
            optimizer.zero_grad()
            loss(model(xx[ix]), yy[ix]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prob = torch.sigmoid(model(vv)).numpy()
        ap = average_precision_score(yv, prob)
        if ap > best + 1e-5:
            best, stale, state = ap, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale == 6:
                break
    model.load_state_dict(state)
    with torch.no_grad():
        prob = torch.sigmoid(model(vv)).numpy()
    return metrics(yv, prob, threshold(yv, prob))


def run(csv, output, epochs=30, seeds=(42,43,44)):
    torch.set_num_threads(2)
    data, _ = load_data(csv)
    tr, va, _ = split_data(data)
    encoder = TabularEncoder().fit(data.iloc[tr])
    x, xv = encoder.transform(data.iloc[tr]), encoder.transform(data.iloc[va])
    y, yv = data.iloc[tr][TARGET].to_numpy(), data.iloc[va][TARGET].to_numpy()
    results = {'partition':'validation only', 'seeds':list(seeds), 'epochs':epochs, 'models':{}}
    for name in ('spline_interaction','quantile_residual','gated_quantile_residual'):
        runs = []
        for seed in seeds:
            score = train(name,x,y,xv,yv,seed,epochs)
            runs.append(score)
            print(name, seed, 'AP',round(score['average_precision'],5),'AUC',round(score['roc_auc'],5),flush=True)
        results['models'][name] = {'runs':runs, 'mean':{k:float(np.mean([r[k] for r in runs])) for k in ('accuracy','recall','f1','roc_auc','average_precision','brier')}}
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(results,indent=2)+'\n')
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path)
    p.add_argument('--output',type=Path,default=Path('results/neural-candidates.json'))
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    a=p.parse_args()
    run(a.csv,a.output,a.epochs,a.seeds)
