import numpy as np


def geometric_median(points, weights=None, max_iter=300, tol=1e-7):
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]

    if weights is None:
        weights = np.ones(n, dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()

    if n <= 2:
        return (points * weights[:, None]).sum(axis=0)

    estimate = (points * weights[:, None]).sum(axis=0)

    for _ in range(max_iter):
        dists = np.linalg.norm(points - estimate, axis=1)
        nonzero = dists > 1e-10
        if not nonzero.any():
            break
        w = np.where(nonzero, weights / np.maximum(dists, 1e-10), 0.0)
        w_sum = w.sum()
        if w_sum < 1e-14:
            break
        new_est = (points * w[:, None]).sum(axis=0) / w_sum
        if np.linalg.norm(new_est - estimate) < tol:
            estimate = new_est
            break
        estimate = new_est

    return estimate


def robust_normalise(v):
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros_like(v)
    finite = np.isfinite(v)
    if not finite.any():
        return out

    f = v[finite]
    med = np.median(f)
    mad = np.median(np.abs(f - med))
    scale = 1.4826 * mad

    if scale < 1e-10:
        return out

    out[finite] = (f - med) / scale
    return out


def compute_temporal_drift(current_z, previous_z):
    if previous_z is None or current_z is None:
        return np.nan
    return float(np.linalg.norm(np.asarray(current_z) - np.asarray(previous_z)))


def compute_marginal_deviation(zk_list, sample_counts=None):
    zk = np.asarray(zk_list, dtype=np.float64)
    n = len(zk)
    if n == 0:
        return np.array([])
    gm = geometric_median(zk, weights=sample_counts)
    return np.array([np.linalg.norm(z - gm) for z in zk])


def compute_class_separation_score(class_centroids, class_spreads,
                                   class_counts=None, min_class_count=10,
                                   distance='euclidean'):
    valid = list(class_centroids.keys())
    if class_counts is not None:
        valid = [c for c in valid if class_counts.get(c, 0) >= min_class_count]
    if len(valid) < 2:
        return np.nan

    centroids = np.array([class_centroids[c] for c in valid], dtype=np.float64)
    spreads = np.array([class_spreads[c] for c in valid], dtype=np.float64)

    if distance == 'cosine':
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        centroids = centroids / np.maximum(norms, 1e-10)

    inter_dists = [
        np.linalg.norm(centroids[i] - centroids[j])
        for i in range(len(valid))
        for j in range(i + 1, len(valid))
    ]
    mean_inter = float(np.mean(inter_dists))

    pos_spreads = spreads[spreads > 1e-10]
    mean_spread = float(np.mean(pos_spreads)) if len(pos_spreads) > 0 else 1e-10

    return -(mean_inter / mean_spread)


def compute_class_conditional_deviation(all_client_stats,
                                        min_clients_per_class=3,
                                        aggregate='mean',
                                        distance='euclidean'):
    n = len(all_client_stats)
    C = np.full(n, np.nan)

    all_classes = set()
    for cs in all_client_stats:
        all_classes.update(cs['class_centroids'].keys())

    client_devs = [[] for _ in range(n)]

    for c in all_classes:
        reporters_idx = [i for i, cs in enumerate(all_client_stats)
                         if c in cs['class_centroids']]
        if len(reporters_idx) < min_clients_per_class:
            continue

        centroids_c = np.array(
            [all_client_stats[i]['class_centroids'][c] for i in reporters_idx],
            dtype=np.float64
        )
        counts_c = np.array(
            [all_client_stats[i]['class_counts'].get(c, 1) for i in reporters_idx],
            dtype=np.float64
        )

        if distance == 'cosine':
            norms = np.linalg.norm(centroids_c, axis=1, keepdims=True)
            centroids_c = centroids_c / np.maximum(norms, 1e-10)

        gm_c = geometric_median(centroids_c, weights=counts_c)
        raw_devs = np.array([np.linalg.norm(cc - gm_c) for cc in centroids_c])

        norm_devs = robust_normalise(raw_devs)

        for local_idx, global_idx in enumerate(reporters_idx):
            client_devs[global_idx].append(float(norm_devs[local_idx]))

    for i in range(n):
        if client_devs[i]:
            C[i] = max(client_devs[i]) if aggregate == 'max' else float(np.mean(client_devs[i]))

    return C


def detection_auroc(scores, is_unreliable):
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return np.nan

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(is_unreliable, dtype=int)

    finite = np.isfinite(scores)
    s, l_ = scores[finite], labels[finite]
    if len(np.unique(l_)) < 2:
        return np.nan
    try:
        return float(roc_auc_score(l_, s))
    except Exception:
        return np.nan


_MODE_WEIGHTS = {
    'uniform':   (0.0, 0.0, 0.0, 0.0),
    'temporal':  (1.0, 0.0, 0.0, 0.0),
    'consensus': (0.0, 1.0, 0.0, 0.0),
    'classcond': (0.0, 0.0, 1.0, 1.0),
    'full':      (0.5, 1.0, 1.0, 1.0),
}


def compute_drift_weights(T, G, A, C, mode='full', tau=1.0, weight_floor=0.0):
    T = np.asarray(T, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    n = len(T)

    if mode not in _MODE_WEIGHTS:
        raise ValueError(f"Unknown drift_mode '{mode}'. "
                         f"Choose from {list(_MODE_WEIGHTS)}")
    w_T, w_G, w_A, w_C = _MODE_WEIGHTS[mode]

    T_n = robust_normalise(T)
    G_n = robust_normalise(G)
    A_n = robust_normalise(A)
    C_n = robust_normalise(C)

    d = w_T * T_n + w_G * G_n + w_A * A_n + w_C * C_n

    if mode == 'uniform':
        return np.ones(n) / n, d

    neg_d = -d / tau
    neg_d -= neg_d.max()
    exp_d = np.exp(neg_d)
    beta = exp_d / exp_d.sum()

    if weight_floor > 0.0:
        beta = np.maximum(beta, weight_floor)
        beta /= beta.sum()

    return beta, d
