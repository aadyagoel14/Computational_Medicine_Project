"""Feature-selection tools for the B-40 project (written by 02_feature_selection.ipynb).

Every fitting function only sees the rows it is given, so when it is called on a
training fold, nothing about the held-out samples can leak into gene selection.
"""
import warnings                                            # silence expected solver warnings
from collections import defaultdict                        # dict of lists for inner-CV scores

import numpy as np                                         # array math
import pandas as pd                                        # tables
import sklearn                                             # to check the installed version
from joblib import Parallel, delayed                       # run outer folds in parallel
from sklearn.base import BaseEstimator, TransformerMixin   # makes the DE filter a pipeline step
from sklearn.exceptions import ConvergenceWarning          # raised when saga stops at max_iter
from sklearn.linear_model import LogisticRegression        # elastic net and HR-only models
from sklearn.metrics import roc_auc_score                  # AUC
from sklearn.model_selection import StratifiedKFold        # inner CV folds
from sklearn.pipeline import Pipeline                      # filter -> scaler -> classifier
from sklearn.preprocessing import StandardScaler           # common scale for all features

SK_NEW = tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8)  # 1.8 changed the elastic-net API


def covariates(df, batch_col, hr_col=None):
    "Adjustment columns: one 0/1 indicator per batch (first batch dropped), plus HR if given."
    parts = [pd.get_dummies(df[batch_col].astype(str), drop_first=True, dtype=float).values]
    if hr_col is not None:
        parts.append(df[[hr_col]].astype(float).values)    # HR as a 0/1 column
    return np.column_stack(parts)


def de_tstats(G, y, C=None):
    """t-statistic for y in  gene ~ covariates + y,  for every gene at once.

    G: samples x genes, y: outcome (0/1), C: samples x covariates (no intercept) or None.
    Returns t, beta (adjusted difference in mean log2 expression, y=1 minus y=0), and residual df.
    """
    G = np.asarray(G, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    D = np.ones((n, 1)) if C is None else np.column_stack([np.ones(n), C])  # intercept + covariates
    D = D[:, np.r_[True, D[:, 1:].std(axis=0) > 0]]         # drop covariates that don't vary here
    Dp = np.linalg.pinv(D)                                  # least-squares solver for the covariates
    rank = np.linalg.matrix_rank(D)                         # number of independent covariate columns
    ry = y - D @ (Dp @ y)                                   # outcome with covariates regressed out
    syy = float(ry @ ry)
    if syy <= 1e-12:
        raise ValueError("pCR is fully explained by the covariates here; there is no within-batch contrast")
    RG = G - D @ (Dp @ G)                                   # every gene with covariates regressed out
    beta = (ry @ RG) / syy                                  # adjusted pCR effect, one per gene
    rss = np.maximum((RG ** 2).sum(axis=0) - beta ** 2 * syy, 0)  # leftover variation per gene
    df = n - rank - 1                                       # residual degrees of freedom
    se = np.sqrt(rss / df / syy)                            # standard error of each beta
    t = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)  # t-statistic (0 if no variation)
    return t, beta, df


def bh(p):
    "Benjamini-Hochberg adjusted p-values (q-values)."
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)                                   # smallest p first
    scaled = p[order] * n / np.arange(1, n + 1)             # p x (number of tests / rank)
    q = np.minimum.accumulate(scaled[::-1])[::-1]           # keep q-values non-decreasing with p
    out = np.empty(n)
    out[order] = np.minimum(q, 1)                           # back to the original order, capped at 1
    return out


def make_logreg(l1_ratio, C, max_iter=3000):
    "Elastic-net logistic regression for scikit-learn before or after version 1.8."
    kw = dict(solver="saga", l1_ratio=l1_ratio, C=C, max_iter=max_iter, tol=1e-3, warm_start=True)
    if not SK_NEW:
        kw["penalty"] = "elasticnet"                        # older versions need the penalty named
    return LogisticRegression(**kw)


def make_unpenalized():
    "Logistic regression with effectively no penalty, for the HR-only reference."
    return LogisticRegression(C=1e6, max_iter=1000)


class CovariateDEFilter(BaseEstimator, TransformerMixin):
    """Pipeline step: keep the k genes with the largest |t| for pCR, adjusting for batch and HR.

    Input: a DataFrame with the gene columns plus batch_col and hr_col.
    Output: the k selected genes plus hr_col (batch is dropped; it never reaches the classifier).
    """

    def __init__(self, k=100, genes=None, batch_col="covar_batch", hr_col="covar_HR"):
        self.k = k                                          # how many genes to keep
        self.genes = genes                                  # candidate genes (the universe)
        self.batch_col = batch_col
        self.hr_col = hr_col

    def fit(self, X, y):
        genes = list(self.genes) if self.genes is not None else [
            c for c in X.columns if c not in (self.batch_col, self.hr_col)]
        t, _, _ = de_tstats(X[genes].values, y, covariates(X, self.batch_col, self.hr_col))
        self.t_ = pd.Series(t, index=genes)                 # every candidate gene's t-statistic
        ranked = self.t_.abs().sort_values(ascending=False, kind="stable")
        self.selected_ = list(ranked.index[: self.k])       # the top k
        return self

    def transform(self, X):
        return X[self.selected_ + [self.hr_col]]            # selected genes + HR

    def get_feature_names_out(self, input_features=None):
        return np.array(self.selected_ + [self.hr_col])


def build_pipeline(k, l1_ratio, C, genes, batch_col="covar_batch", hr_col="covar_HR", max_iter=3000):
    "DE filter -> StandardScaler -> elastic-net logistic regression, as one Pipeline."
    return Pipeline([("de", CovariateDEFilter(k=k, genes=genes, batch_col=batch_col, hr_col=hr_col)),
                     ("scale", StandardScaler()),
                     ("clf", make_logreg(l1_ratio, C, max_iter))])


def tune_and_fit(Xtr, ytr, genes, grid, inner_splits=5, seed=0,
                 batch_col="covar_batch", hr_col="covar_HR", max_iter=3000):
    """Pick k, l1_ratio and C by inner-CV AUC on the training rows only, then refit on all of them.

    Genes are ranked once per inner fold (the ranking doesn't depend on k, l1_ratio or C), and
    the C values are fit from strongest to weakest penalty with warm starts, which keeps this fast.
    Returns the fitted Pipeline, the chosen settings, and their mean inner AUC.
    """
    ytr = np.asarray(ytr, dtype=int)
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    scores = defaultdict(list)                              # (k, l1_ratio, C) -> AUC in each inner fold
    for a, b in inner.split(np.zeros(len(ytr)), ytr):
        A, B = Xtr.iloc[a], Xtr.iloc[b]                     # inner-train and inner-validation rows
        t, _, _ = de_tstats(A[genes].values, ytr[a], covariates(A, batch_col, hr_col))
        order = np.argsort(-np.abs(t), kind="stable")       # genes ranked on inner-train only
        for k in sorted(grid["k"]):
            cols = [genes[i] for i in order[:k]] + [hr_col] # top k genes + HR
            sc = StandardScaler().fit(A[cols])              # scaling learned from inner-train only
            Za, Zb = sc.transform(A[cols]), sc.transform(B[cols])
            for l1 in grid["l1_ratio"]:
                clf = make_logreg(l1, min(grid["C"]), max_iter)
                for C in sorted(grid["C"]):                 # strongest penalty first, then weaker
                    clf.set_params(C=C)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        clf.fit(Za, ytr[a])                 # warm start from the previous C
                    scores[(k, l1, C)].append(roc_auc_score(ytr[b], clf.predict_proba(Zb)[:, 1]))
    mean_auc = {key: float(np.mean(v)) for key, v in scores.items()}
    best = max(mean_auc, key=mean_auc.get)                  # ties go to the smallest k (tried first)
    model = build_pipeline(*best, genes=genes, batch_col=batch_col, hr_col=hr_col, max_iter=max_iter)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(Xtr, ytr)                                 # final fit on every training row
    return model, dict(zip(("k", "l1_ratio", "C"), best)), mean_auc[best]


def fit_fold(Xdf, y, train_idx, test_idx, genes, grid, inner_splits, seed, batch_col, hr_col, max_iter):
    "One outer fold: tune and fit on train_idx, predict test_idx, and fit the HR-only reference."
    model, best, inner_auc = tune_and_fit(Xdf.loc[train_idx], y.loc[train_idx], genes, grid,
                                          inner_splits, seed, batch_col, hr_col, max_iter)
    prob = model.predict_proba(Xdf.loc[test_idx])[:, 1]            # genes + HR prediction
    ref = make_unpenalized().fit(Xdf.loc[train_idx, [hr_col]], y.loc[train_idx])
    prob_hr = ref.predict_proba(Xdf.loc[test_idx, [hr_col]])[:, 1]  # HR-only prediction
    names = model.named_steps["de"].selected_ + [hr_col]
    coef = pd.Series(model.named_steps["clf"].coef_[0], index=names)  # standardized coefficients
    return {"test_idx": list(test_idx), "prob": prob, "prob_hr": prob_hr,
            "best": best, "inner_auc": inner_auc, "coef": coef}


def run_scheme(Xdf, y, fold_col, genes, grid, inner_splits=5, seed=0,
               batch_col="covar_batch", hr_col="covar_HR", max_iter=3000, n_jobs=1):
    """Outer CV over one fold column (-1 = sample not used).

    Returns three tables: out-of-fold predictions per sample, settings and AUC per fold,
    and the nonzero gene coefficients per fold.
    """
    used = fold_col[fold_col >= 0]
    folds = sorted(used.unique())
    jobs = [(used.index[used != f], used.index[used == f]) for f in folds]  # (train, test) per fold
    out = Parallel(n_jobs=n_jobs)(
        delayed(fit_fold)(Xdf, y, tr, te, genes, grid, inner_splits, seed, batch_col, hr_col, max_iter)
        for tr, te in jobs)
    oof, info, coefs = [], [], []
    for f, r in zip(folds, out):
        oof.append(pd.DataFrame({"sample_id": r["test_idx"], "fold": f,
                                 "prob": r["prob"], "prob_hr": r["prob_hr"]}))
        yt = y.loc[r["test_idx"]]
        g = r["coef"].drop(hr_col)                                  # gene coefficients only
        info.append({"fold": f, **r["best"], "inner_auc": r["inner_auc"],
                     "test_auc": roc_auc_score(yt, r["prob"]) if yt.nunique() == 2 else np.nan,
                     "n_genes_nonzero": int((g != 0).sum()), "hr_coef": float(r["coef"][hr_col])})
        g = g[g != 0]
        coefs.append(pd.DataFrame({"fold": f, "gene": g.index, "coef": g.values}))
    return pd.concat(oof, ignore_index=True), pd.DataFrame(info), pd.concat(coefs, ignore_index=True)


def selection_frequency(coefs, n_fits):
    "Share of fits in which each gene had a nonzero coefficient, its mean coefficient, and sign agreement."
    g = coefs.groupby("gene")["coef"]
    return (pd.DataFrame({"freq": g.size() / n_fits,
                          "mean_coef": g.mean(),
                          "sign_agreement": g.apply(lambda c: max((c > 0).mean(), (c < 0).mean()))})
            .sort_values("freq", ascending=False))


def mean_pairwise_jaccard(sets):
    "Average Jaccard similarity over every pair of gene sets."
    vals = [len(a & b) / len(a | b) if (a | b) else 1.0
            for i, a in enumerate(sets) for b in sets[i + 1:]]
    return float(np.mean(vals)) if vals else float("nan")


def auc_ci(y, p, n_boot=1000, seed=0):
    "AUC with a percentile bootstrap 95% interval."
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))                 # resample patients with replacement
        if len(np.unique(y[i])) == 2:
            boots.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(roc_auc_score(y, p)), float(lo), float(hi)


def eta_squared(values, groups):
    "Share of the variance in values explained by group membership."
    v = pd.Series(np.asarray(values, dtype=float))
    g = pd.Series(np.asarray(groups)).astype(str)
    total = float(((v - v.mean()) ** 2).sum())
    between = float(((v.groupby(g).transform("mean") - v.mean()) ** 2).sum())
    return between / total if total > 0 else 0.0


def eta_perm_test(values, groups, n_perm=1000, seed=0):
    "Observed eta-squared, its average under shuffled groups, and a permutation p-value."
    rng = np.random.default_rng(seed)
    obs = eta_squared(values, groups)
    null = np.array([eta_squared(values, rng.permutation(np.asarray(groups))) for _ in range(n_perm)])
    return obs, float(null.mean()), float((1 + (null >= obs).sum()) / (1 + n_perm))
