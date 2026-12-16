"""Small statistics helpers (numpy / scipy only)."""
import numpy as np
from scipy import stats as st


def bootstrap_ci(x, n_boot=2000, alpha=0.05, seed=0):
    """Mean and percentile bootstrap CI over cases."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_wilcoxon(a, b):
    """Two-sided paired Wilcoxon signed-rank p-value; 1.0 if all differences are zero."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.all(d == 0):
        return 1.0
    return float(st.wilcoxon(d).pvalue)


def auroc(score, label):
    """Rank-based AUROC for 'score high => label True'. NaN if a class is empty."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = st.rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
