#!/usr/bin/env python3
"""
Extended benchmark for the appendices: PIT, maximal F1, PRBEP and AUC on
many OpenML binary classification data sets.

For each data set, the minority class is taken as positive. Logistic regression
and gradient boosting are trained on a stratified half of the data and evaluated
on the other half, over N_SPLITS random splits. All measures are computed exactly
from the test-set scores with ranked_measures() from benchmarks.py.

Outputs:
  1. Per data set: prevalence, mean PIT, maximal F1, PRBEP and AUC over splits
     for each model, and the number of members labelled positive at r_b relative
     to the number of positives.
  2. Ranking agreement: over all data sets and splits, how often each measure
     ranks the two models in the same order as PIT.
  3. Variability: on the first split, the bootstrap standard deviation of each
     measure (N_BOOT resamples of the test set), and its ratio to that of PIT.
  4. The effect on PIT of removing the easiest half of the test negatives, which
     is zero unless some of the removed negatives were labelled positive at r_b.
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from benchmarks import ranked_measures, models

warnings.filterwarnings('ignore')
N_SPLITS = 5
N_BOOT = 200
SEED = 2023

# OpenML data set ids (binary classification, a range of sizes and prevalences)
DATASETS = {
    'credit-g': 31, 'diabetes': 37, 'spambase': 44, 'mammography': 310,
    'oil_spill': 311, 'pc4': 1049, 'pc3': 1050, 'kc1': 1067, 'pc1': 1068,
    'bank-marketing': 1461, 'blood-transfusion': 1464, 'climate-crashes': 1467,
    'ilpd': 1480, 'ozone-level': 1487, 'phoneme': 1489, 'qsar-biodeg': 1494,
    'adult': 1590, 'wilt': 40983,
}


def load(data_id):
    d = fetch_openml(data_id=data_id, as_frame=True)
    X, y = d.data, d.target.astype(str)
    minority = y.value_counts().idxmin()
    for c in X.columns:                      # treat numeric-looking categoricals as numbers
        if X[c].dtype.name == 'category':
            try:
                X[c] = X[c].astype(float)
            except (ValueError, TypeError):
                pass
    return X, (y == minority).astype(int).to_numpy()


def measures(s, y):
    m = ranked_measures(s, y)
    return dict(PIT=m['C'], F1max=m['F1max'], PRBEP=m['PRBEP'], AUC=m['A'],
                lab_ratio=m['k_b'] / m['P'], F1rb=m['F1_rb'])


rows, agree, var_rows, easy = [], [], [], []
rng = np.random.default_rng(SEED)
for name, did in DATASETS.items():
    X, y = load(did)
    res = {'LR': [], 'GB': []}
    for split in range(N_SPLITS):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, stratify=y, random_state=SEED + split)
        scores = {}
        for mname, model in models(X).items():
            key = 'LR' if mname.startswith('Logistic') else 'GB'
            model.fit(Xtr, ytr)
            s = model.predict_proba(Xte)[:, 1]
            scores[key] = s
            res[key].append(measures(s, yte))
            # removing the easiest half of the negatives should leave PIT unchanged
            neg = np.where(yte == 0)[0]
            removed = neg[np.argsort(s[neg])[:len(neg) // 2]]
            keep = np.setdiff1d(np.arange(len(yte)), removed)
            m_all = ranked_measures(s, yte)
            labelled_removed = (s[removed] >= m_all['r_b']).sum()   # removed negatives that were labelled positive
            change = ranked_measures(s[keep], yte[keep])['C'] - res[key][-1]['PIT']
            easy.append(dict(data=name, model=key, split=split, labelled_removed=labelled_removed, change=change))
        d = {k: np.sign(res['GB'][-1][k] - res['LR'][-1][k]) for k in ['PIT', 'F1max', 'PRBEP', 'AUC']}
        agree.append(d)
        if split == 0:
            boot = {k: {m: [] for m in ['PIT', 'F1max', 'PRBEP', 'AUC']} for k in scores}
            for _ in range(N_BOOT):
                i = rng.integers(0, len(yte), len(yte))
                if yte[i].sum() < 2:
                    continue
                for k, s in scores.items():
                    mb = measures(s[i], yte[i])
                    for m in boot[k]:
                        boot[k][m].append(mb[m])
            for k in boot:
                var_rows.append(dict(data=name, model=k, **{m: np.std(v) for m, v in boot[k].items()}))
    for k in res:
        df = pd.DataFrame(res[k]).mean()
        rows.append(dict(data=name, n=len(y), prev=y.mean(), model=k, **df.to_dict()))
    print('done', name, flush=True)

tab = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print('\nMean over %d splits' % N_SPLITS)
print(tab.to_string(index=False, float_format=lambda v: '%.3f' % v))

A = pd.DataFrame(agree)
print('\nRanking agreement with PIT (GB vs LR), over %d data set x split cases:' % len(A))
for k in ['F1max', 'PRBEP', 'AUC']:
    print('  %-6s %.0f%%' % (k, 100 * (A[k] == A['PIT']).mean()))
print('  PIT and F1max disagree in %d cases; PIT and AUC in %d' % ((A['F1max'] != A['PIT']).sum(), (A['AUC'] != A['PIT']).sum()))

V = pd.DataFrame(var_rows)
print('\nBootstrap standard deviation (first split, %d resamples)' % N_BOOT)
print(V.to_string(index=False, float_format=lambda v: '%.3f' % v))
for k in ['F1max', 'PRBEP', 'AUC']:
    print('  median SD(PIT)/SD(%s) = %.2f' % (k, (V['PIT'] / V[k]).median()))
E = pd.DataFrame(easy)
print('\nRemoving the easiest half of the test negatives:')
print('  PIT exactly unchanged in %d of %d cases' % ((E['change'].abs() < 1e-12).sum(), len(E)))
print('  in every changed case, some removed negatives were labelled positive at r_b:',
      bool((E.loc[E['change'].abs() >= 1e-12, 'labelled_removed'] > 0).all()))
print(E.loc[E['change'].abs() >= 1e-12].groupby(['data', 'model'])['change'].agg(['count', 'mean']).to_string(float_format=lambda v: '%+.3f' % v))

# Save results for the tables in the appendices
import os
os.makedirs('results', exist_ok=True)
tab.to_csv('results/extended_means.csv', index=False)
A.to_csv('results/extended_ranking.csv', index=False)
V.to_csv('results/extended_bootstrap_sd.csv', index=False)
E.to_csv('results/extended_easy_removal.csv', index=False)
