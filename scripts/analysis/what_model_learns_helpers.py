"""Helpers copied from what_model_learns.py (that script runs its whole analysis on import)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def onehot(s, ref_levels):
    return np.stack([(s == lv).to_numpy() for lv in ref_levels], 1).astype(float)


def cv_logit(X, y, folds, C=0.5):
    out = np.full(len(y), np.nan)
    for f in np.unique(folds):
        te = folds == f
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[~te], y[~te])
        out[te] = m.predict_proba(X[te])[:, 1]
    return out
