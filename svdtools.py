"""
svdtools.py - exam cheatsheet helpers for SVD / dimensionality reduction.

Usage in Colab:
    !wget -q -O svdtools.py https://raw.githubusercontent.com/<USER>/<REPO>/main/svdtools.py
    import svdtools as st
    help(st)            # lists every function with its docstring

Convention: by default each COLUMN of M is one data point (samples='cols').
Pass samples='rows' if each ROW is a data point.
"""

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------- loading
def load(path_or_url):
    """Load a .npy file from a local path or a URL (downloads it with wget)."""
    import os
    import subprocess
    if path_or_url.startswith("http"):
        fname = path_or_url.split("/")[-1]
        subprocess.run(["wget", "-q", "-O", fname, path_or_url], check=True)
        path_or_url = fname
    if not os.path.exists(path_or_url):
        raise FileNotFoundError(path_or_url)
    return np.load(path_or_url)


# ---------------------------------------------------------------- inspect
def info(M, tol=None):
    """Print shape, numerical rank and singular values of M. Returns the rank."""
    S = np.linalg.svd(M, compute_uv=False)
    r = np.linalg.matrix_rank(M, tol=tol)
    print("shape:", M.shape)
    print("rank :", r)
    print("singular values:", np.round(S[:min(10, len(S))], 6))
    return r


def plot_singular_values(M, log=True):
    """Plot the singular values: the 'elbow' shows the effective rank."""
    S = np.linalg.svd(M, compute_uv=False)
    plt.figure()
    plt.plot(np.arange(1, len(S) + 1), S, "o-")
    if log:
        plt.yscale("log")
    plt.xlabel("index")
    plt.ylabel("singular value")
    plt.title("Singular values")
    plt.grid(True)
    plt.show()
    return S


# ---------------------------------------------------------------- centering
def center(M, samples="cols"):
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
        M, mu = center(M, samples)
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


def reconstruct(Y, basis, mu=None, samples="cols"):
    """Go back from reduced coordinates Y to the original space."""
    X = basis @ Y if samples == "cols" else Y @ basis
    return X if mu is None else X + mu


def low_rank(M, r):
    """Best rank-r approximation of M (same shape as M)."""
    U, S, VT = np.linalg.svd(M, full_matrices=False)
    return (U[:, :r] * S[:r]) @ VT[:r]


def rel_error(M, Mhat):
    """Relative Frobenius error ||M - Mhat|| / ||M||."""
    return np.linalg.norm(M - Mhat) / np.linalg.norm(M)


# ---------------------------------------------------------------- plotting
def flip(Y, x=False, y=False, swap=False, samples="cols"):
    """Fix SVD sign ambiguity / orientation of 2-D points.
    x=True mirrors left-right, y=True mirrors up-down, swap=True swaps axes."""
    Y = Y.copy() if samples == "cols" else Y.T.copy()
    if swap:
        Y = Y[[1, 0]]
    if x:
        Y[0] = -Y[0]
    if y:
        Y[1] = -Y[1]
    return Y if samples == "cols" else Y.T


def plot2d(Y, samples="cols", s=5, title=None):
    """Scatter 2-D points with equal axis scaling (text/shapes keep their form)."""
    P = Y if samples == "cols" else Y.T
    plt.figure()
    plt.scatter(P[0], P[1], s=s)
    plt.axis("equal")
    if title:
        plt.title(title)
    plt.show()


def plot3d(Y, samples="cols", s=5, title=None):
    """Scatter 3-D points."""
    P = Y if samples == "cols" else Y.T
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.scatter(P[0], P[1], P[2], s=s)
    if title:
        ax.set_title(title)
    plt.show()


# ---------------------------------------------------------------- one-liner
def quick(M, samples="cols", do_center=False, flip_x=False, flip_y=False):
    """Everything at once: info -> reduce to rank -> plot (2-D or 3-D)."""
    info(M)
    Y, basis, S, mu = reduce(M, samples=samples, do_center=do_center)
    Y = flip(Y, x=flip_x, y=flip_y, samples=samples)
    k = Y.shape[0] if samples == "cols" else Y.shape[1]
    if k == 2:
        plot2d(Y, samples=samples)
    elif k == 3:
        plot3d(Y, samples=samples)
    else:
        print(f"reduced dimension is {k}; plot manually")
    return Y
