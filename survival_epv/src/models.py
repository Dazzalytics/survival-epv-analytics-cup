"""LOGO-CV training helpers (HistGradientBoosting). All returned predictions are out-of-fold."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from src.features import CATEGORICAL, assert_no_leak

PARAMS = dict(max_iter=100, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=500,
              l2_regularization=1.0, max_features=0.8, early_stopping=False)
# stronger regularisation for chance-terminal / sparse heads (H4, H5, H7); chosen among 3 configs on LOGO (disclosed)
PARAMS_SPARSE = dict(max_iter=60, learning_rate=0.05, min_samples_leaf=1000, max_leaf_nodes=8)

def _model(kind, cols, seed, monotone=None, params=None):
    p = dict(PARAMS); p.update(params or {})
    cat = [c in CATEGORICAL for c in cols]
    kw = dict(categorical_features=cat if any(cat) else None, random_state=seed, **p)
    if monotone and kind == "reg":
        kw["monotonic_cst"] = [monotone.get(c, 0) for c in cols]
    return HistGradientBoostingRegressor(**kw) if kind == "reg" else HistGradientBoostingClassifier(**kw)

def logo_multi(df, cols, y, pred_dfs, kind="reg", w=None, seeds=(0,), monotone=None, classes=None, params=None):
    """One LOGO fit, predictions for several frames (each must have a gid column)."""
    assert_no_leak(cols)
    yv = np.asarray(y); wv = None if w is None else np.asarray(w)
    nout = 1 if kind == "reg" else len(classes)
    outs = [np.zeros((len(p), nout)) for p in pred_dfs]
    for g in sorted(df.gid.unique()):
        tr = (df.gid != g).values
        for s in seeds:
            m = _model(kind, cols, s, monotone, params)
            m.fit(df.loc[tr, cols], yv[tr], sample_weight=None if wv is None else wv[tr])
            for k, pdf in enumerate(pred_dfs):
                te = (pdf.gid == g).values
                if te.sum() == 0: continue
                X = pdf.loc[te, cols]
                if kind == "reg": outs[k][te, 0] += m.predict(X) / len(seeds)
                else:
                    pr = m.predict_proba(X); full = np.zeros((te.sum(), nout))
                    for j, c in enumerate(m.classes_): full[:, list(classes).index(c)] = pr[:, j]
                    outs[k][te] += full / len(seeds)
    return [o[:, 0] if kind == "reg" else o for o in outs]

def logo(df, cols, y, kind="reg", w=None, seeds=(0,), monotone=None, classes=None, params=None,
         pred_df=None, override=None):
    """Leave-one-game-out. Train on df (minus game g), predict on pred_df (default df) rows of game g.
    override: dict col->value applied to prediction rows (for counterfactual/zone loops); may be list of dicts."""
    assert_no_leak(cols)
    pred_df = df if pred_df is None else pred_df
    ovs = override if isinstance(override, list) else [override]
    yv = np.asarray(y); wv = None if w is None else np.asarray(w)
    nout = 1 if kind == "reg" else len(classes)
    out = [np.zeros((len(pred_df), nout)) for _ in ovs]
    for g in sorted(df.gid.unique()):
        tr = (df.gid != g).values; te = (pred_df.gid == g).values
        if te.sum() == 0: continue
        for s in seeds:
            m = _model(kind, cols, s, monotone, params)
            m.fit(df.loc[tr, cols], yv[tr], sample_weight=None if wv is None else wv[tr])
            for k, ov in enumerate(ovs):
                X = pred_df.loc[te, cols].copy()
                if ov:
                    for c, v in ov.items(): X[c] = v
                if kind == "reg":
                    out[k][te, 0] += m.predict(X) / len(seeds)
                else:
                    pr = m.predict_proba(X); full = np.zeros((te.sum(), nout))
                    for j, c in enumerate(m.classes_): full[:, list(classes).index(c)] = pr[:, j]
                    out[k][te] += full / len(seeds)
    out = [o[:, 0] if kind == "reg" else o for o in out]
    return out if isinstance(override, list) else out[0]
