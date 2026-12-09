"""
svdtools.py - exam cheatsheet helpers for SVD / dimensionality reduction.

Usage in Colab:
    !wget -q -O svdtools.py https://raw.githubusercontent.com/ahmetdenizeroz/colab_tools/main/svdtools.py
    import svdtools as st
    help(st)            # lists every function with its docstring

Convention: by default each COLUMN of M is one data point (samples='cols').
Pass samples='rows' if each ROW is a data point.
"""

import numpy as np


def info(M, tol=None):
    """Print shape, numerical rank and singular values of M. Returns the rank."""
    S = np.linalg.svd(M, compute_uv=False)
    r = np.linalg.matrix_rank(M, tol=tol)
    print("shape:", M.shape)
    print("rank :", r)
    print("singular values:", np.round(S[:min(10, len(S))], 6))
    return r


# ---------------------------------------------------------------- centering
def zero_mean(M, samples="cols"):
    """Subtract the mean data point. Returns (Mc, mu).
    samples='cols' -> mu has shape (d, 1); samples='rows' -> mu has shape (1, d)."""
    axis = 1 if samples == "cols" else 0
    mu = M.mean(axis=axis, keepdims=True)
    return M - mu, mu


# ---------------------------------------------------------------- reduction
def reduce(M, r=None, samples="cols", do_center=False):
    """Project the data onto its top-r singular vectors.

    r=None -> use the numerical rank of M.
    Returns (Y, basis, S, mu):
        samples='cols': Y has shape (r, n)  ; basis = U[:, :r]   (d x r)
        samples='rows': Y has shape (n, r)  ; basis = VT[:r, :]  (r x d)
        mu = mean that was subtracted (None if do_center=False)
    """
    mu = None
    if do_center:
        M, mu = zero_mean(M, samples)
    if r is None:
        r = np.linalg.matrix_rank(M)
    U, S, VT = np.linalg.svd(M, full_matrices=False)
    if samples == "cols":
        basis = U[:, :r]
        Y = basis.T @ M              # = S[:r, None] * VT[:r]
    else:
        basis = VT[:r, :]
        Y = M @ basis.T              # = U[:, :r] * S[:r]
    return Y, basis, S, mu


def low_rank_estimation(M, r):
    """Best rank-r approximation of M (same shape as M)."""
    U, S, VT = np.linalg.svd(M, full_matrices=False)
    return (U[:, :r] * S[:r]) @ VT[:r]


def rel_error(M, Mhat):
    """Relative Frobenius error ||M - Mhat|| / ||M||.
    0 = identical, 0.05 = Mhat is off by about 5% of M's size."""
    return np.linalg.norm(M - Mhat) / np.linalg.norm(M)
