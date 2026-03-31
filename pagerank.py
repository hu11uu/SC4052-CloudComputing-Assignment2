"""
pagerank.py
===========
Core PageRank implementations used in Assignment 2.

Provides:
  - load_snap_graph()            : parse SNAP edge-list format (.txt)
  - build_google_matrix()        : dense Google matrix  (small graphs only)
  - build_sparse_transition()    : sparse link matrix   (large graphs)
  - closed_form_pagerank()       : exact solution via linear solve  O(N^3)
  - power_iteration_pagerank()   : sparse power iteration            O(|E| * iters)
  - top_n_pagerank()             : return top-n nodes by PageRank score

Usage
-----
    from pagerank import power_iteration_pagerank, load_snap_graph
    adj  = load_snap_graph("web-Google.txt")
    pr, iters = power_iteration_pagerank(adj, p=0.15)
    top10 = top_n_pagerank(pr, n=10)
"""

import numpy as np
from scipy import sparse


# ─────────────────────────────────────────────────────────────────────────────
# Graph loading
# ─────────────────────────────────────────────────────────────────────────────

def load_snap_graph(filepath: str) -> dict:
    """
    Parse a SNAP-format edge list (tab-separated, lines starting with '#' are
    comments) and return an adjacency dictionary {node_id: [out-neighbours]}.

    Parameters
    ----------
    filepath : str
        Path to a .txt file in SNAP format (e.g. web-Google.txt).

    Returns
    -------
    dict  {str_node_id: [str_neighbour, ...]}
    """
    adj = {}
    with open(filepath, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            src, dst = parts[0], parts[1]
            if src not in adj:
                adj[src] = []
            if dst not in adj:
                adj[dst] = []
            adj[src].append(dst)
    return adj


# ─────────────────────────────────────────────────────────────────────────────
# Matrix construction
# ─────────────────────────────────────────────────────────────────────────────

def build_google_matrix(adj: dict, p: float = 0.15):
    """
    Build the column-stochastic Google matrix G as a DENSE matrix.

        G = (1 - p) * M  +  (p / N) * 1 * 1^T

    Only used for small graphs (N <= ~2,000). For large graphs use
    build_sparse_transition() and the sparse power iteration instead.

    Parameters
    ----------
    adj : dict  Adjacency dictionary {node: [out-neighbours]}.
    p   : float Teleportation probability. Default 0.15.

    Returns
    -------
    G     : np.ndarray  shape (N, N)  Google matrix (dense)
    M     : np.ndarray  shape (N, N)  link matrix (dense)
    nodes : list        ordered node labels
    """
    nodes = sorted(adj.keys())
    N = len(nodes)
    idx = {n: i for i, n in enumerate(nodes)}

    M = np.zeros((N, N))
    for src, targets in adj.items():
        valid = [t for t in targets if t in idx]
        if valid:
            for tgt in valid:
                M[idx[tgt], idx[src]] += 1.0 / len(valid)
        else:
            # Dangling node: distribute probability uniformly
            M[:, idx[src]] = 1.0 / N

    G = (1 - p) * M + (p / N) * np.ones((N, N))
    return G, M, nodes


def build_sparse_transition(adj: dict):
    """
    Build the column-stochastic link matrix M as a SPARSE CSR matrix.

    The teleportation term is NOT stored here — it is applied as a
    rank-1 update during each power iteration step, so we never need
    to materialise the dense N x N Google matrix:

        pi_new = (1-p) * M_sparse * pi  +  (p/N) * 1  +  dangling_correction

    Memory: O(|E|) instead of O(N^2).
    For web-Google.txt: ~40 MB sparse vs ~5 TB dense.

    Parameters
    ----------
    adj : dict  Adjacency dictionary.

    Returns
    -------
    M_sparse     : scipy.sparse.csr_matrix  Column-stochastic link matrix
    nodes        : list                      Ordered node labels
    dangling_mask: np.ndarray (bool)         True for dangling nodes
    """
    nodes = sorted(adj.keys())
    N = len(nodes)
    idx = {n: i for i, n in enumerate(nodes)}

    rows, cols, data = [], [], []
    dangling_mask = np.zeros(N, dtype=bool)

    for src, targets in adj.items():
        j = idx[src]
        valid = [t for t in targets if t in idx]
        if valid:
            w = 1.0 / len(valid)
            for tgt in valid:
                rows.append(idx[tgt])
                cols.append(j)
                data.append(w)
        else:
            # Dangling node — mass redistributed in power iteration
            dangling_mask[j] = True

    M_sparse = sparse.csr_matrix((data, (rows, cols)), shape=(N, N))
    return M_sparse, nodes, dangling_mask


# ─────────────────────────────────────────────────────────────────────────────
# Closed-form PageRank  (dense, small graphs only)
# ─────────────────────────────────────────────────────────────────────────────

def closed_form_pagerank(adj: dict, p: float = 0.15) -> dict:
    """
    Compute PageRank in closed form by solving the linear system:

        [I - (1-p) * M] * pi = (p/N) * 1
     => pi = (p/N) * [I - (1-p)*M]^{-1} * 1

    Uses numpy.linalg.solve (LU decomposition).
    Complexity O(N^3) — suitable for N <= ~2,000 only.

    Parameters
    ----------
    adj : dict  Adjacency dictionary.
    p   : float Teleportation probability.

    Returns
    -------
    dict  {node: pagerank_score}  (scores sum to 1)
    """
    _, M, nodes = build_google_matrix(adj, p)
    N = len(nodes)
    A = np.eye(N) - (1 - p) * M
    b = (p / N) * np.ones(N)
    pi = np.linalg.solve(A, b)
    pi = np.abs(pi) / np.abs(pi).sum()
    return dict(zip(nodes, pi))


# ─────────────────────────────────────────────────────────────────────────────
# Power-iteration PageRank  (sparse, scales to millions of nodes)
# ─────────────────────────────────────────────────────────────────────────────

def power_iteration_pagerank(adj: dict, p: float = 0.15,
                              tol: float = 1e-8, max_iter: int = 200):
    """
    Compute PageRank via power iteration.

    Automatically selects dense (N <= 2000) or sparse (N > 2000) implementation.

    Sparse iteration formula:
        pi^{(k+1)} = (1-p) * M_sparse * pi^{(k)}
                   + (p/N) * 1
                   + (1-p) * (dangling_mass / N) * 1

    The dangling correction term redistributes probability mass from
    pages with no outlinks uniformly across all pages, maintaining
    the stochasticity of the Markov chain without a dense matrix.

    Convergence: ||pi^{(k+1)} - pi^{(k)}||_1 < tol

    Parameters
    ----------
    adj      : dict  Adjacency dictionary.
    p        : float Teleportation probability.
    tol      : float L1-norm convergence threshold.
    max_iter : int   Maximum iterations.

    Returns
    -------
    dict  {node: pagerank_score}  (scores sum to 1)
    int   Number of iterations taken
    """
    if len(adj) > 2000:
        return _sparse_power_iteration(adj, p, tol, max_iter)
    else:
        return _dense_power_iteration(adj, p, tol, max_iter)


def _dense_power_iteration(adj, p, tol, max_iter):
    """Dense power iteration for small graphs."""
    G, _, nodes = build_google_matrix(adj, p)
    N = len(nodes)
    pi = np.ones(N) / N
    for it in range(1, max_iter + 1):
        pi_new = G @ pi
        if np.linalg.norm(pi_new - pi, 1) < tol:
            pi = pi_new
            break
        pi = pi_new
    pi = pi / pi.sum()
    return dict(zip(nodes, pi)), it


def _sparse_power_iteration(adj, p, tol, max_iter):
    """
    Sparse power iteration for large graphs.
    Memory: O(|E|) — handles web-Google.txt (875k nodes, 5M edges) easily.
    """
    M_sparse, nodes, dangling_mask = build_sparse_transition(adj)
    N = len(nodes)
    pi = np.ones(N) / N

    for it in range(1, max_iter + 1):
        # Redistribute dangling node mass uniformly
        dangling_mass = pi[dangling_mask].sum()

        # Sparse matrix-vector multiply (core step)
        pi_new = (1 - p) * M_sparse.dot(pi)

        # Teleportation + dangling correction (both uniform across all nodes)
        pi_new += (p / N + (1 - p) * dangling_mass / N)

        if np.linalg.norm(pi_new - pi, 1) < tol:
            pi = pi_new
            break
        pi = pi_new

    pi = pi / pi.sum()
    return dict(zip(nodes, pi)), it


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def top_n_pagerank(pr: dict, n: int = 10) -> list:
    """Return the top-n nodes sorted by descending PageRank score."""
    return sorted(pr.items(), key=lambda x: x[1], reverse=True)[:n]
