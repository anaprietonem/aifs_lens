"""The metrics of the attention diagnostics.

The same definitions for the encoder and the decoder (see "The metrics" in
the report): normalized entropy, hub share, weighted target distance, and
the Dirichlet energy among the targets with its ratio to equal weights;
plus ring_band, the part of a field made of the waves along each latitude
ring (the stripes of the O96 learned numbers).

A query point i gives weights a_ij (sum 1) to K_i targets j with values
x_j. In a mapper the queries are the destination nodes of the edges and
the targets are their sources.

Moved from cell 3 of aifs_laplacian_entrophy.ipynb without changes to the
calculations (only the helper names lost their leading underscore).
"""

import numpy as np
import torch
from scipy import sparse

def build_biadjacency(graph, edge_type, n_src, n_dst):
    """Sparse biadjacency B (n_src x n_dst) from a HeteroData edge type."""
    edge_index = graph[edge_type]["edge_index"].numpy()
    row, col = edge_index[0], edge_index[1]
    return sparse.coo_matrix(
        (np.ones(len(row)), (row, col)), shape=(n_src, n_dst)
    ).tocsr()


def summarize_degrees(deg, name):
    deg = np.asarray(deg)
    stats = {
        "n": deg.size,
        "mean": deg.mean(),
        "std": deg.std(),
        "min": deg.min(),
        "max": deg.max(),
        "cv": deg.std() / deg.mean() if deg.mean() > 0 else np.nan,
    }
    print(f"[{name}] n={stats['n']} mean={stats['mean']:.2f} "
          f"std={stats['std']:.2f} min={stats['min']:.0f} "
          f"max={stats['max']:.0f} cv={stats['cv']:.4f}")
    return stats


def compute_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------
# 3. Mapper attention, per node (encoder and decoder)
# ---------------------------------------------------------------------


def per_node_attention_entropy(edge_index, alpha, n_dst, eps=1e-12):
    """Per-destination-node entropy of incoming attention weights, for
    EVERY destination node at once, all heads -- the same entropy formula
    as mapper_attention_diagnostics's single-node version, vectorized via
    scatter-sum (np.add.at) so it works over the whole graph in one pass
    instead of filtering edges per node.

    Args:
        edge_index: (2, n_edges) [src_idx, dst_idx] (from
            capture_full_mapper_attention).
        alpha: (n_edges, n_heads) post-softmax attention weights.
        n_dst: number of destination nodes.

    Returns:
        entropy: (n_dst, n_heads) array. A destination node with zero
            incoming edges gets NaN (entropy undefined) -- mask these out
            before plotting/summarising.
        degree: (n_dst,) incoming-edge count per destination node, for
            context (e.g. to check whether low entropy correlates with
            low degree, which would be a trivial degree effect rather
            than a real attention pattern).
    """
    dst = edge_index[1]
    n_heads = alpha.shape[1]
    logA = np.log(np.clip(alpha, eps, 1.0))
    contrib = -(alpha * logA)  # (n_edges, n_heads)

    entropy = np.zeros((n_dst, n_heads), dtype=np.float64)
    np.add.at(entropy, dst, contrib)

    degree = np.zeros(n_dst, dtype=np.int64)
    np.add.at(degree, dst, 1)
    entropy[degree == 0] = np.nan
    return entropy, degree


# ---------------------------------------------------------------------
# 4. The metrics. Same definitions for the encoder, the processor and the
#    decoder (see the section "The metrics" at the top of the notebook).
#    A query point i gives weights a_ij (sum 1) to K_i targets j with
#    values x_j.
# ---------------------------------------------------------------------
R_EARTH_KM = 6371.0


def great_circle_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Inputs in radians (numpy or torch,
    broadcastable)."""
    if isinstance(lat1, torch.Tensor):
        c = torch.sin(lat1) * torch.sin(lat2) + torch.cos(lat1) * torch.cos(lat2) * torch.cos(lon1 - lon2)
        return R_EARTH_KM * torch.arccos(c.clamp(-1.0, 1.0))
    c = np.sin(lat1) * np.sin(lat2) + np.cos(lat1) * np.cos(lat2) * np.cos(lon1 - lon2)
    return R_EARTH_KM * np.arccos(np.clip(c, -1.0, 1.0))


def per_node_target_dirichlet_energy(edge_index, alpha, x_src, n_dst, chunk=32):
    """Dirichlet energy among the targets of each query point.

    For query j with targets i and weights a_ij (sum to 1):
        E_j = 1/2 sum_i sum_k a_ij a_kj |x_i - x_k|^2 / C
            = sum_i a_ij |x_i - mean_j|^2 / C,   mean_j = sum_i a_ij x_i
    (C = number of channels). It is the Dirichlet energy of x on the
    small graph of all targets of j, with edge weights a_ij a_kj. Only
    target values are compared with each other, so all compared values
    are the same type.

    In a mapper the targets are the SOURCE nodes of the edges (the nodes
    that the destination reads from). The sums run on the GPU (float64).

    Args:
        edge_index: (2, n_edges) [src_idx, dst_idx].
        alpha: (n_edges,) weights for one head, or None for equal weights
            (the reference that does not depend on attention).
        x_src: (n_src, C) target (source) values, numpy or torch.
        n_dst: number of query (destination) nodes.
        chunk: channels per step (keeps memory small for wide values).

    Returns:
        energy: (n_dst,) E_j; NaN if the node has no target.
        conc: (n_dst,) sum of the squared weights, sum_i a_ij^2. Unequal
            weights make E_j smaller by the factor (1 - conc), also when
            the weights have no relation to the values; the Dirichlet
            energy ratio removes this (concentration_corrected).
    """
    dev = compute_device()
    src = torch.as_tensor(np.asarray(edge_index[0]), device=dev, dtype=torch.long)
    dst = torch.as_tensor(np.asarray(edge_index[1]), device=dev, dtype=torch.long)
    if alpha is None:
        w = torch.ones(src.shape[0], device=dev, dtype=torch.float64)
    else:
        w = torch.as_tensor(np.asarray(alpha), device=dev).to(torch.float64)
    row_sum = torch.zeros(n_dst, device=dev, dtype=torch.float64).index_add_(0, dst, w)
    inv = torch.where(row_sum > 0, 1.0 / row_sum.clamp(min=1e-300), torch.zeros_like(row_sum))
    w = w * inv[dst]
    conc = torch.zeros(n_dst, device=dev, dtype=torch.float64).index_add_(0, dst, w * w)

    x = torch.as_tensor(x_src, device=dev)
    n_ch = x.shape[1]
    out = torch.zeros(n_dst, device=dev, dtype=torch.float64)
    for c0 in range(0, n_ch, chunk):
        xs = x[:, c0:c0 + chunk].to(torch.float64)[src]            # (n_edges, chunk)
        wx = w[:, None] * xs
        mean = torch.zeros((n_dst, xs.shape[1]), device=dev, dtype=torch.float64).index_add_(0, dst, wx)
        second = torch.zeros_like(mean).index_add_(0, dst, wx * xs)
        out += (second - mean * mean).clamp(min=0).sum(dim=1)
        del xs, wx, mean, second
    out /= n_ch
    out[row_sum == 0] = float("nan")
    conc[row_sum == 0] = float("nan")
    return out.cpu().numpy(), conc.cpu().numpy()


def concentration_corrected(energy, conc, min_free=0.05):
    """E / (1 - sum of squared weights). For weights with no relation to
    the values, this is an estimate of the variance of the target values,
    the same for any weights. Nodes with almost all weight on one target
    (1 - conc < min_free) give no stable value and become NaN."""
    free = 1.0 - np.asarray(conc)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(free >= min_free, np.asarray(energy) / free, np.nan)


def mean_ratio(weighted_c, uniform_c):
    """Dirichlet energy ratio per head: mean corrected energy of the head /
    mean corrected energy with equal weights, on the nodes where the two
    values are available (a ratio of means, not a mean of ratios)."""
    weighted_c = np.atleast_2d(np.asarray(weighted_c).T).T
    out = np.full(weighted_c.shape[1], np.nan)
    for h in range(weighted_c.shape[1]):
        ok = np.isfinite(weighted_c[:, h]) & np.isfinite(uniform_c)
        if ok.any():
            out[h] = weighted_c[ok, h].mean() / uniform_c[ok].mean()
    return out


def log2_ratio(weighted_c, uniform_c):
    """log2(head / equal weights) per node and head, both corrected."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = weighted_c / uniform_c[:, None]
        return np.where((uniform_c[:, None] > 0) & (weighted_c > 0), np.log2(r), np.nan)


def hub_half_weight_share(col_sums, n_targets):
    """Part of the targets that together receive half of all the weight."""
    col = np.sort(np.asarray(col_sums, dtype=np.float64))[::-1]
    return (np.searchsorted(np.cumsum(col), 0.5 * col.sum()) + 1) / n_targets


def mapper_measures(edge_index, alpha, n_dst, src_latlon_rad=None, dst_latlon_rad=None,
                    target_dirichlet_ratio=None):
    """The metrics for one mapper (encoder or decoder), per head. The
    destination nodes are the queries and the source nodes are their
    targets. Same definitions as per_layer_attention_diagnostics.

    Args:
        edge_index: (2, n_edges) [src_idx, dst_idx].
        alpha: (n_edges, n_heads) attention weights.
        n_dst: number of destination nodes.
        src_latlon_rad, dst_latlon_rad: optional (n, 2) lat/lon in radians,
            for the target distance.
        target_dirichlet_ratio: optional (n_heads,) from the Dirichlet
            energy cells, copied into the result.

    Returns a dict of (n_heads,) arrays: normalized_entropy (mean over the
    destinations of entropy / log K; destinations with K = 1 are not
    used), hub_half_weight_share, target_distance_km and
    target_distance_ratio (if positions are given), target_dirichlet_ratio
    (if given); and the scalar hub_half_weight_share_equal (the value
    with equal weights, not exactly 0.5 because the sources do not all
    have the same number of edges).
    """
    src, dst = np.asarray(edge_index[0]), np.asarray(edge_index[1])
    alpha = np.asarray(alpha, dtype=np.float64)
    deg = np.bincount(dst, minlength=n_dst).astype(np.float64)
    has = deg > 1
    n_src_used = len(np.unique(src))
    if src_latlon_rad is not None:
        s_ll, d_ll = np.asarray(src_latlon_rad, dtype=np.float64), np.asarray(dst_latlon_rad, dtype=np.float64)
        d_edge = great_circle_km(s_ll[src, 0], s_ll[src, 1], d_ll[dst, 0], d_ll[dst, 1])
        d_eq = np.bincount(dst, weights=d_edge, minlength=n_dst)[deg > 0] / deg[deg > 0]

    keys = ["normalized_entropy", "hub_half_weight_share"]
    if src_latlon_rad is not None:
        keys += ["target_distance_km", "target_distance_ratio"]
    out = {k: np.full(alpha.shape[1], np.nan) for k in keys}
    for h in range(alpha.shape[1]):
        a = alpha[:, h]
        ent = np.bincount(dst, weights=-(a * np.log(np.clip(a, 1e-12, 1.0))), minlength=n_dst)
        out["normalized_entropy"][h] = (ent[has] / np.log(deg[has])).mean()
        out["hub_half_weight_share"][h] = hub_half_weight_share(np.bincount(src, weights=a), n_src_used)
        if src_latlon_rad is not None:
            D = np.bincount(dst, weights=a * d_edge, minlength=n_dst)[deg > 0]
            out["target_distance_km"][h] = D.mean()
            out["target_distance_ratio"][h] = D.mean() / d_eq.mean()
    out["hub_half_weight_share_equal"] = hub_half_weight_share(
        np.bincount(src, weights=1.0 / deg[dst]), n_src_used)
    if target_dirichlet_ratio is not None:
        out["target_dirichlet_ratio"] = np.asarray(target_dirichlet_ratio, dtype=np.float64)
    return out


# ---------------------------------------------------------------------
# 5. Direction of the weights of a mapper (encoder and decoder), by latitude
# ---------------------------------------------------------------------
# Bands of the query points, with the sign of the latitude: the global mean can hide a direction that
# changes with the latitude (towards the pole in both hemispheres; west in the middle latitudes, east in
# the tropics; the layout of the grids).
DIRECTION_BANDS = {"70-90 N": (70, 91), "30-60 N": (30, 60), "20 S-20 N": (-20, 20), "30-60 S": (-60, -30),
                   "70-90 S": (-91, -70)}


def weight_arrows(dst, dev, bearing, n_dst):
    """The arrow of each query point: sum_j dev_ij exp(i bearing_ij), dev = weight - equal weight (so equal
    weights give 0 also where the sources are not spread evenly). Real part: north; imaginary part: east."""
    u = np.exp(1j * np.asarray(bearing, dtype=np.float64))
    dev = np.asarray(dev, dtype=np.float64)
    return (np.bincount(dst, weights=dev * u.real, minlength=n_dst)
            + 1j * np.bincount(dst, weights=dev * u.imag, minlength=n_dst))


def arrows_by_band(arrow, lat_deg):
    """For each DIRECTION_BANDS band: the mean arrow (complex; a side common to the band) and the mean
    length of the arrows (each point's own preference, whatever the side)."""
    mean, length = [], []
    for lo, hi in DIRECTION_BANDS.values():
        sel = (lat_deg >= lo) & (lat_deg < hi)
        mean.append(arrow[sel].mean() if sel.any() else np.nan)
        length.append(np.abs(arrow[sel]).mean() if sel.any() else np.nan)
    return np.array(mean), np.array(length)




# ---------------------------------------------------------------------
# 6. The scale of the weights of a mapper head (its stencil)
# ---------------------------------------------------------------------






# ---------------------------------------------------------------------
# 7. The matrices of the attention heads (weights only, no data)
# ---------------------------------------------------------------------
def _product_singular(A, B):
    """Singular values and left singular vectors of A @ B.T for tall A [m, d] and B [n, d], via two QR
    decompositions (the product is m x n with rank <= d; only d x d matrices are decomposed)."""
    Qa, Ra = torch.linalg.qr(A)
    Qb, Rb = torch.linalg.qr(B)
    U, S, _ = torch.linalg.svd(Ra @ Rb.T)
    return S, Qa @ U


def head_matrix_measures(Wq, Wk, Wv, Wo, n_heads, explained=0.9):
    """For each head h, from the weights only (rows of Wq, Wk, Wv: the heads one after the other, d each;
    columns of Wo the same):
      OV_h = Wo[:, h] Wv[h]  (what the head writes to the output for a value input; rank <= d)
      QK_h = Wq[h].T Wk[h] / sqrt(d)  (the score of a query and a key input)
    Returns: ov_norm, qk_norm (Frobenius); ov_sv, qk_sv [heads, d] singular values; ov_rank, qk_rank (effective
    number of directions, (sum s^2)^2 / sum s^4: 1 = one direction, d = all equal); ov_k (directions that hold
    the `explained` part of sum s^2); overlap [heads, heads] of the output spaces (the first ov_k left singular
    vectors): |U_h^T U_g|_F^2 / min(k_h, k_g), 0: orthogonal, 1: one inside the other (random spaces of k
    directions in the output space: about k / output size)."""
    Wq, Wk, Wv, Wo = (torch.as_tensor(w).detach().double().cpu() for w in (Wq, Wk, Wv, Wo))
    d = Wv.shape[0] // n_heads
    res = {k: np.zeros(n_heads) for k in ("ov_norm", "qk_norm", "ov_rank", "qk_rank")}
    res["ov_k"] = np.zeros(n_heads, dtype=int)
    res["ov_sv"], res["qk_sv"] = np.zeros((n_heads, d)), np.zeros((n_heads, d))
    spaces = []
    for h in range(n_heads):
        r = slice(h * d, (h + 1) * d)
        s_ov, U = _product_singular(Wo[:, r], Wv[r].T)
        s_qk, _ = _product_singular(Wq[r].T, Wk[r].T)
        s_qk = s_qk / d ** 0.5
        for key, s in (("ov", s_ov), ("qk", s_qk)):
            s2 = s.pow(2)
            res[f"{key}_sv"][h] = s.numpy()
            res[f"{key}_norm"][h] = float(s2.sum().sqrt())
            res[f"{key}_rank"][h] = float(s2.sum() ** 2 / s2.pow(2).sum().clamp(min=1e-300))
        cum = torch.cumsum(s_ov.pow(2), 0) / s_ov.pow(2).sum()
        k = int(torch.searchsorted(cum, torch.tensor(explained, dtype=cum.dtype)).item()) + 1
        res["ov_k"][h] = k
        spaces.append(U[:, :k])
    ov = np.zeros((n_heads, n_heads))
    for h in range(n_heads):
        for g in range(n_heads):
            ov[h, g] = float((spaces[h].T @ spaces[g]).pow(2).sum()) / min(spaces[h].shape[1], spaces[g].shape[1])
    res["overlap"] = ov
    res["out_size"] = Wo.shape[0]
    return res


STRIPE_K_MAX = 24          # the stripes of the O96 learned numbers: the waves k 5-24 along each latitude ring


def _rings(lat, lon):
    """The points of each latitude ring, in order of longitude."""
    lat_r = np.round(lat, 5)
    order = np.lexsort((lon, lat_r))
    return np.split(order, np.flatnonzero(np.diff(lat_r[order])) + 1)


def ring_band(lat, lon, Y, k_min=5, k_max=STRIPE_K_MAX):
    """The part of Y [points, numbers] made of the waves k_min <= k <= k_max along each latitude ring (no mean)."""
    band = np.zeros(Y.shape, dtype=np.float64)
    for idx in _rings(lat, lon):
        F = np.fft.rfft(Y[idx].astype(np.float64), axis=0)
        k = np.arange(F.shape[0])
        F[(k < k_min) | (k > k_max)] = 0
        band[idx] = np.fft.irfft(F, n=len(idx), axis=0)
    return band
