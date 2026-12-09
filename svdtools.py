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


# ---------------------------------------------------------------- data generation
def data_in_subspace(n=3, m=50, d=2, normal_dist=True):
    """m random points (columns) in R^n that all lie in one d-dim subspace.
    Returns M (n x m) with rank d."""
    gen = np.random.randn if normal_dist else np.random.rand
    if not (0 < d <= n and d <= m):
        raise ValueError("need 0 < d <= n and d <= m")
    B, _ = np.linalg.qr(gen(n, d))      # orthonormal basis, n x d
    return B @ gen(d, m)


def data_from_union_of_subspaces(d=3, D=[1, 2], N=[20, 200], data_scaler=1,
                                 normal_data=True, shuffle=False):
    """Data from several subspaces in R^d, stacked side by side.
    D = dimension of each subspace, N = number of points in each.
    Example: d=3, D=[1,2], N=[20,200] -> 20 points on a line + 200 on a plane, M is 3x220.
    Returns (M, labels): labels[i] = which subspace column i came from.
    shuffle=True mixes the columns (labels are shuffled the same way)."""
    if len(D) != len(N):
        raise ValueError("D and N must have the same length")
    M = np.hstack([data_in_subspace(d, Ni, Di, normal_data) for Di, Ni in zip(D, N)])
    labels = np.repeat(np.arange(len(D)), N)
    if shuffle:
        p = np.random.permutation(M.shape[1])
        M, labels = M[:, p], labels[p]
    return M * data_scaler, labels


# ---------------------------------------------------------------- subspaces
def basis(M, r=None):
    """Orthonormal basis (d x r) of the subspace spanned by the columns of M."""
    if r is None:
        r = np.linalg.matrix_rank(M)
    U, S, VT = np.linalg.svd(M, full_matrices=False)
    return U[:, :r]


def dist_to_subspace(X, B):
    """Distance of each column of X to the subspace with orthonormal basis B.
    ~0 -> the point lies in that subspace."""
    X = X.reshape(len(X), -1)
    R = X - B @ (B.T @ X)           # part of X outside the subspace
    return np.linalg.norm(R, axis=0)


def shape_interaction(M, r=None):
    """Shape interaction matrix Q = V_r V_r^T (n x n, n = number of points).
    If the subspaces are INDEPENDENT (rank(M) = sum of their dimensions),
    Q[i, j] = 0 whenever points i and j come from different subspaces.
    View it with plt.imshow(abs(Q))."""
    if r is None:
        r = np.linalg.matrix_rank(M)
    U, S, VT = np.linalg.svd(M, full_matrices=False)
    V = VT[:r].T
    return V @ V.T


def segment_subspaces(M, k, dims=None, r=None, refine=True, restarts=10, iters=50):
    """Split the columns of M into k subspaces. Returns labels (length n).

    Step 1: spectral clustering on |Q| (shape interaction matrix).
            Exact when the subspaces are independent.
    Step 2 (refine=True): k-subspaces, i.e. k-means where the 'centers' are
            subspaces: fit a subspace to each group, move every point to the
            subspace closest to it, repeat. Also tries random restarts and keeps
            the best result, so it can handle dependent subspaces
            (e.g. two planes in R^3).
    dims = list of subspace dimensions if you know them (e.g. [1, 2]);
           otherwise each group's dimension is estimated from its rank.
    r    = rank to use for Q. With noisy data matrix_rank gives full rank:
           look at the singular values (info(M)) and pass the real rank.
    """
    from sklearn.cluster import SpectralClustering
    Q = np.abs(shape_interaction(M, r))
    labels = SpectralClustering(n_clusters=k, affinity="precomputed",
                                random_state=0).fit_predict(Q)
    if not refine:
        return labels
    best, best_err = labels, _ksub_error(M, labels, k, dims)
    starts = [labels] + [np.random.randint(k, size=M.shape[1]) for _ in range(restarts)]
    for lab in starts:
        lab, err = _k_subspaces(M, lab, k, dims, iters)
        if err < best_err - 1e-12:
            best, best_err = lab, err
    return best


def _group_dims(M, labels, k, dims):
    if dims is not None:
        return list(dims)
    out = []
    for c in range(k):
        Mc = M[:, labels == c]
        out.append(max(1, np.linalg.matrix_rank(Mc, tol=1e-6 * max(1, np.abs(M).max())))
                   if Mc.shape[1] else 1)
    return out


def _fit_bases(M, labels, k, dims):
    ds = _group_dims(M, labels, k, dims)
    Bs = []
    for c in range(k):
        Mc = M[:, labels == c]
        if Mc.shape[1] < ds[c]:      # empty / too small group -> random basis
            Mc = np.random.randn(M.shape[0], ds[c])
        Bs.append(basis(Mc, min(ds[c], Mc.shape[1])))
    return Bs


def _ksub_error(M, labels, k, dims):
    Bs = _fit_bases(M, labels, k, dims)
    D = np.vstack([dist_to_subspace(M, B) for B in Bs])
    return np.sum(D[labels, np.arange(M.shape[1])] ** 2)


def _k_subspaces(M, labels, k, dims, iters):
    if dims is None:  # dims needed to stop groups from growing to full rank
        dims = _group_dims(M, labels, k, None)
        dims = [min(dd, M.shape[0] - 1) for dd in dims]
    for _ in range(iters):
        Bs = _fit_bases(M, labels, k, dims)
        D = np.vstack([dist_to_subspace(M, B) for B in Bs])
        new = D.argmin(axis=0)
        if np.array_equal(new, labels):
            break
        labels = new
    return labels, _ksub_error(M, labels, k, dims)


def group_info(M, labels):
    """Print size and rank of each group; returns list of ranks.
    Also says whether the subspaces are independent (sum of ranks == rank(M))."""
    ranks = []
    for c in np.unique(labels):
        Mc = M[:, labels == c]
        r = np.linalg.matrix_rank(Mc)
        ranks.append(r)
        print(f"group {c}: {Mc.shape[1]} points, rank {r}")
    total = np.linalg.matrix_rank(M)
    print(f"rank(M) = {total}, sum of group ranks = {sum(ranks)} ->",
          "independent" if total == sum(ranks) else "NOT independent")
    return ranks


def accuracy(true_labels, labels):
    """Fraction of correctly grouped points (cluster numbers may be permuted)."""
    from itertools import permutations
    t, p = np.asarray(true_labels), np.asarray(labels)
    ks = np.unique(np.concatenate([t, p]))
    best = 0
    for perm in permutations(ks):
        mapped = np.array([perm[np.searchsorted(ks, x)] for x in p])
        best = max(best, np.mean(mapped == t))
    return best


# ---------------------------------------------------------------- plotting
def plot_data(M, labels=None, counts=None, title="Data", samples="cols",
              interactive=True, auto_reduce=True, size=3, show=True):
    """Scatter plot of 2-D or 3-D data, optionally colored by group.

    M        : data, each column is a point (samples='rows' if rows are points)
    labels   : one label per point, e.g. the output of segment_subspaces
    counts   : block sizes instead of labels, e.g. [100, 50, 120]
               (first 100 points = group 0, next 50 = group 1, ...), like CData's NoColor3D
    interactive : 3-D with plotly (rotatable); False -> matplotlib
    auto_reduce : more than 3 rows -> project to the top 3 singular directions first
    2-D plots use equal axis scaling and 3-D plots use real proportions,
    so shapes and text aren't stretched.
    Returns the figure (show=False to only build it).
    """
    import matplotlib.pyplot as plt
    P = np.asarray(M, dtype=float)
    if samples == "rows":
        P = P.T
    if P.ndim != 2:
        raise ValueError("M must be a 2-D array")
    n = P.shape[1]

    if counts is not None:
        if sum(counts) != n:
            raise ValueError(f"counts add up to {sum(counts)}, but there are {n} points")
        labels = np.repeat(np.arange(len(counts)), counts)
    labels = np.zeros(n, int) if labels is None else np.asarray(labels)
    if len(labels) != n:
        raise ValueError(f"{len(labels)} labels for {n} points")
    groups = np.unique(labels)

    d = P.shape[0]
    if d > 3:
        if not auto_reduce:
            raise ValueError(f"data is {d}-D; use reduce() first or auto_reduce=True")
        k = min(3, np.linalg.matrix_rank(P))
        U, S, VT = np.linalg.svd(P, full_matrices=False)
        P = U[:, :k].T @ P
        print(f"data was {d}-D; plotting its projection onto the top {k} singular directions")
        d = k
    if d == 1:
        P = np.vstack([P, np.zeros(n)])
        d = 2

    names = [f"group {g}" for g in groups] if len(groups) > 1 else ["data"]

    if d == 2:
        fig, ax = plt.subplots()
        for g, name in zip(groups, names):
            m = labels == g
            ax.scatter(P[0, m], P[1, m], s=size * 3, label=name)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_title(title)
        ax.grid(True)
        if len(groups) > 1:
            ax.legend()
        if show:
            plt.show()
        return fig

    # d == 3
    if interactive:
        try:
            import plotly.graph_objects as go
            traces = [go.Scatter3d(x=P[0, labels == g], y=P[1, labels == g],
                                   z=P[2, labels == g], name=name,
                                   mode="markers", marker=dict(size=size))
                      for g, name in zip(groups, names)]
            fig = go.Figure(data=traces)
            fig.update_layout(title=dict(text=title, x=0.5),
                              scene=dict(aspectmode="data"))
            if show:
                fig.show()
            return fig
        except ImportError:
            print("plotly not available, using matplotlib")
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    for g, name in zip(groups, names):
        m = labels == g
        ax.scatter(P[0, m], P[1, m], P[2, m], s=size * 3, label=name)
    ax.set_box_aspect(np.ptp(P, axis=1) + 1e-12)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z"); ax.set_title(title)
    if len(groups) > 1:
        ax.legend()
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------- CUR
def CUR(M, r, c=None, method="leverage", return_parts=False, seed=None):
    """Rank-r approximation of M built from ACTUAL columns and rows of M.

    M ~ C @ U @ R
        C = c columns of M   (m x c)
        R = c rows of M      (c x n)
        U = small c x c linking matrix, truncated to rank r
    Unlike SVD, C and R are real data (interpretable), but the result is a bit
    less accurate than low_rank_estimation(M, r), which is the best possible.

    r      : target rank
    c      : how many columns/rows to pick (default: min(2r, size); must be >= r)
             more columns/rows -> more accurate
    method : how to pick them
        'leverage' - columns/rows that matter most for the top-r singular
                     vectors are more likely to be picked (most accurate)
        'norm'     - probability proportional to squared length
                     (classic CUR, no SVD needed)
        'uniform'  - completely random
    return_parts=True -> returns (RES, C, U, R, col_idx, row_idx)
    """
    rng = np.random.default_rng(seed)
    M = np.asarray(M, dtype=float)
    m, n = M.shape
    if not 0 < r <= min(m, n):
        raise ValueError(f"r must be between 1 and {min(m, n)}")
    if c is None:
        c = min(2 * r, m, n)
    c = int(min(max(c, r), m, n))

    if method == "leverage":
        U_, S_, VT_ = np.linalg.svd(M, full_matrices=False)
        pc = np.sum(VT_[:r] ** 2, axis=0)        # column leverage scores
        pr = np.sum(U_[:, :r] ** 2, axis=1)      # row leverage scores
    elif method == "norm":
        pc = np.sum(M ** 2, axis=0)
        pr = np.sum(M ** 2, axis=1)
    elif method == "uniform":
        pc, pr = np.ones(n), np.ones(m)
    else:
        raise ValueError("method must be 'leverage', 'norm' or 'uniform'")

    def pick(p, size, k):
        p = p + 1e-12                            # avoid zero probabilities
        return np.sort(rng.choice(size, k, replace=False, p=p / p.sum()))

    col_idx, row_idx = pick(pc, n, c), pick(pr, m, c)
    C, R = M[:, col_idx], M[row_idx, :]

    # best rank-r matrix whose columns lie in span(C) and rows in span(R):
    # orthonormal bases Qc, Qr -> squeeze M into them -> keep top r -> expand back
    Qc, _ = np.linalg.qr(C)                    # m x c
    Qr, _ = np.linalg.qr(R.T)                  # n x c
    core = Qc.T @ M @ Qr                       # c x c
    cu, cs, cvt = np.linalg.svd(core)
    RES = Qc @ ((cu[:, :r] * cs[:r]) @ cvt[:r]) @ Qr.T
    U = np.linalg.pinv(C) @ RES @ np.linalg.pinv(R)   # so that RES = C @ U @ R
    if return_parts:
        return RES, C, U, R, col_idx, row_idx
    return RES
