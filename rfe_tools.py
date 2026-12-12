"""SVM-RFE tools for the B-40 project (written by 02b_rfe_selection.ipynb).

Every fitting function only sees the rows it is given. When it is called on a training fold,
nothing about the held-out samples reaches gene ranking, elimination, tuning, or calibration.
"""
import warnings                                            # silence expected solver warnings
from collections import defaultdict                        # dicts of lists for inner-CV results

import numpy as np                                         # array math
import pandas as pd                                        # tables
from joblib import Parallel, delayed                       # outer folds in parallel
from sklearn.exceptions import ConvergenceWarning          # raised if the SVM stops at max_iter
from sklearn.linear_model import LogisticRegression        # Platt curve
from sklearn.metrics import roc_auc_score                  # AUC
from sklearn.model_selection import StratifiedKFold        # inner CV folds
from sklearn.preprocessing import StandardScaler           # common scale for all features
from sklearn.svm import LinearSVC                          # linear SVM

import fs_tools                                            # 02's DE filter, reused unchanged


def make_svm(C, max_iter=20000):
    """Linear soft-margin SVM with a class-weighted hinge loss.

    Without weights, a hinge-loss SVM on imbalanced data with a weak signal can collapse to
    w = 0 ("call everyone non-pCR"). Weighting each class by 1 / its frequency prevents that;
    the Platt curve fitted afterwards restores probabilities on the natural pCR scale.
    """
    return LinearSVC(C=C, loss="hinge", dual=True, class_weight="balanced", max_iter=max_iter)


def de_pool(df, y, genes, k_pool, batch_col, hr_col):
    "02's DE ranking (gene ~ batch + HR + pCR) on these rows; returns the top k_pool genes, best first."
    t, _, _ = fs_tools.de_tstats(df[genes].values, y, fs_tools.covariates(df, batch_col, hr_col))
    order = np.argsort(-np.abs(t), kind="stable")           # largest |t| first
    return [genes[i] for i in order[:k_pool]]


def rfe_path(Z, y, n_genes, C, sizes, step_frac=0.1, max_iter=20000):
    """Recursive feature elimination with a linear SVM; HR is never removed.

    Z: standardized matrix; the first n_genes columns are genes and the last column is HR.
    Returns {size: (column indices kept, fitted SVM)} for every reachable size in `sizes`,
    and the genes in elimination order (first removed ... last remaining).
    """
    sizes = sorted(s for s in sizes if s <= n_genes)         # reachable sizes, smallest first
    if not sizes:
        raise ValueError("every size in the grid is larger than the number of genes in the pool")
    hr = Z.shape[1] - 1                                      # HR's column index
    keep = list(range(n_genes))                              # genes still in the model
    saved, removed = {}, []
    while True:
        cols = keep + [hr]                                   # current genes + HR
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            svm = make_svm(C, max_iter).fit(Z[:, cols], y)
        if len(keep) in sizes:
            saved[len(keep)] = (list(cols), svm)             # keep the model fitted at this size
        if len(keep) <= sizes[0]:
            break                                            # reached the smallest size
        w = np.abs(svm.coef_[0][:-1])                        # gene weights only (HR excluded)
        next_size = max(s for s in sizes if s < len(keep))   # the next size that must not be skipped
        n_drop = max(1, int(step_frac * len(keep)))          # about 10% of the remaining genes...
        n_drop = min(n_drop, len(keep) - next_size)          # ...but land exactly on each size
        weakest = np.argsort(w, kind="stable")[:n_drop]      # positions of the smallest weights
        removed += [keep[i] for i in weakest]                # record them, weakest first
        drop = set(weakest.tolist())
        keep = [g for i, g in enumerate(keep) if i not in drop]
    return saved, removed + keep


def tune_and_fit_rfe(Xtr, ytr, genes, k_pool=500, c_grid=(0.001, 0.01, 0.1), sizes=(5, 10, 20, 50, 100, 500),
                     inner_splits=5, seed=0, batch_col="covar_batch", hr_col="covar_HR",
                     step_frac=0.1, max_iter=20000):
    """Choose C and the number of genes by inner-CV AUC on training rows only, then refit on all of them.

    The final model's own training scores are mapped to probabilities with a logistic (Platt) curve.
    Each fold's curve is fit to that fold's model, so all folds' probabilities share one scale.
    Returns: a bundle with everything needed to predict, the chosen settings, their inner AUC,
    and the full inner-CV curve {(C, size): mean AUC}.
    """
    ytr = np.asarray(ytr, dtype=int)
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    auc = defaultdict(list)                                  # (C, size) -> AUC in each inner fold
    for a, b in inner.split(np.zeros(len(ytr)), ytr):
        A, B = Xtr.iloc[a], Xtr.iloc[b]                      # inner-train and inner-validation rows
        pool = de_pool(A, ytr[a], genes, k_pool, batch_col, hr_col)  # pool ranked on inner-train only
        sc = StandardScaler().fit(A[pool + [hr_col]])        # scaling from inner-train only
        Za, Zb = sc.transform(A[pool + [hr_col]]), sc.transform(B[pool + [hr_col]])
        for C in sorted(c_grid):
            saved, _ = rfe_path(Za, ytr[a], len(pool), C, sizes, step_frac, max_iter)
            for s, (cols, svm) in saved.items():
                score = svm.decision_function(Zb[:, cols])   # SVM score (signed, unscaled)
                auc[(C, s)].append(roc_auc_score(ytr[b], score))
    mean_auc = {key: float(np.mean(v)) for key, v in auc.items()}
    candidates = sorted(mean_auc, key=lambda k: (k[1], k[0]))  # fewest genes first, then smallest C
    best = max(candidates, key=mean_auc.get)                 # ties go to the simpler model
    C, size = best

    pool = de_pool(Xtr, ytr, genes, k_pool, batch_col, hr_col)   # final pool from all training rows
    sc = StandardScaler().fit(Xtr[pool + [hr_col]])
    Z = sc.transform(Xtr[pool + [hr_col]])
    saved, order = rfe_path(Z, ytr, len(pool), C, sizes, step_frac, max_iter)
    cols, svm = saved[size]                                  # the model at the chosen size
    train_score = svm.decision_function(Z[:, cols]).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(train_score, ytr)  # this model's scores -> probability
    bundle = {"pool": pool, "scaler": sc, "cols": cols, "svm": svm, "platt": platt, "hr_col": hr_col,
              "genes": [pool[i] for i in cols[:-1]],         # selected genes (HR is the last column)
              "weights": svm.coef_[0][:-1].copy(),           # their standardized SVM weights
              "hr_weight": float(svm.coef_[0][-1]),
              "w_norm": float(np.linalg.norm(svm.coef_)),    # ~0 would mean a degenerate SVM
              "elimination_order": [pool[i] for i in order]}
    return bundle, {"C": C, "n_genes": size}, mean_auc[best], mean_auc


def predict_rfe(bundle, X):
    "SVM score and calibrated probability for new rows."
    Z = bundle["scaler"].transform(X[bundle["pool"] + [bundle["hr_col"]]])
    score = bundle["svm"].decision_function(Z[:, bundle["cols"]])
    return score, bundle["platt"].predict_proba(score.reshape(-1, 1))[:, 1]


def fit_fold_rfe(Xdf, y, train_idx, test_idx, genes, settings):
    "One outer fold: tune and fit SVM-RFE on train_idx, predict test_idx, and fit the HR-only reference."
    bundle, best, inner_auc, curve = tune_and_fit_rfe(Xdf.loc[train_idx], y.loc[train_idx], genes, **settings)
    score, prob = predict_rfe(bundle, Xdf.loc[test_idx])
    hr_col = settings.get("hr_col", "covar_HR")
    ref = fs_tools.make_unpenalized().fit(Xdf.loc[train_idx, [hr_col]], y.loc[train_idx])
    prob_hr = ref.predict_proba(Xdf.loc[test_idx, [hr_col]])[:, 1]
    return {"test_idx": list(test_idx), "score": score, "prob": prob, "prob_hr": prob_hr,
            "best": best, "inner_auc": inner_auc, "curve": curve,
            "genes": bundle["genes"], "weights": bundle["weights"], "hr_weight": bundle["hr_weight"],
            "w_norm": bundle["w_norm"]}


def run_scheme_rfe(Xdf, y, fold_col, genes, settings, n_jobs=1):
    """Outer CV over one fold column (-1 = sample not used).

    Returns four tables: out-of-fold predictions, settings and AUC per fold,
    selected genes with weights per fold, and the inner-CV curve per fold.
    """
    used = fold_col[fold_col >= 0]
    folds = sorted(used.unique())
    jobs = [(used.index[used != f], used.index[used == f]) for f in folds]   # (train, test) per fold
    out = Parallel(n_jobs=n_jobs)(
        delayed(fit_fold_rfe)(Xdf, y, tr, te, genes, settings) for tr, te in jobs)
    oof, info, sel, curves = [], [], [], []
    for f, r in zip(folds, out):
        oof.append(pd.DataFrame({"sample_id": r["test_idx"], "fold": f, "score": r["score"],
                                 "prob": r["prob"], "prob_hr": r["prob_hr"]}))
        yt = y.loc[r["test_idx"]]
        info.append({"fold": f, **r["best"], "inner_auc": r["inner_auc"],
                     "test_auc": roc_auc_score(yt, r["prob"]) if yt.nunique() == 2 else np.nan,
                     "hr_weight": r["hr_weight"], "w_norm": r["w_norm"]})
        sel.append(pd.DataFrame({"fold": f, "gene": r["genes"], "coef": r["weights"]}))
        curves.append(pd.DataFrame([{"fold": f, "C": c, "n_genes": s, "inner_auc": v}
                                    for (c, s), v in r["curve"].items()]))
    return (pd.concat(oof, ignore_index=True), pd.DataFrame(info),
            pd.concat(sel, ignore_index=True), pd.concat(curves, ignore_index=True))


def within_batch_auc(score, label, batch):
    "AUC using only pCR vs. non-pCR pairs processed in the same batch (ties count half)."
    num, den = 0.0, 0
    for _, d in pd.DataFrame({"s": np.asarray(score), "y": np.asarray(label),
                              "b": np.asarray(batch)}).groupby("b"):
        pos, neg = d.loc[d["y"] == 1, "s"].values, d.loc[d["y"] == 0, "s"].values
        if len(pos) and len(neg):
            diff = pos[:, None] - neg[None, :]                # every pCR vs. non-pCR pair in this batch
            num += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            den += diff.size
    return num / den, den
