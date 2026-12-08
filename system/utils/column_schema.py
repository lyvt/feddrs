import numpy as np


_BENIGN_LABEL = {
    'nslkdd':  0,
    'nb_iot':  0,
    'nb_iot_k50': 0,
    'bot_iot': 2,
    'bot_iot_small': 2,
    'bot_iot_old59': 2,
    'toniot': 5,
    'toniot_binary': 0,
    'nslkdd_binary': 0,
    'wsn_ds': 3,
}

_VALID_RANGE = {
    'nslkdd':  (0.0, 1.0),
    'nb_iot':  (0.0, 1.0),
    'nb_iot_k50': (0.0, 1.0),
    'bot_iot': (0.0, 1.0),
    'bot_iot_small': (0.0, 1.0),
    'bot_iot_old59': (0.0, 1.0),
    'toniot': (0.0, 1.0),
    'toniot_binary': (0.0, 1.0),
    'nslkdd_binary': (0.0, 1.0),
    'wsn_ds': (0.0, 1.0),
}

_N_UNIQUE_THRESHOLD = 5


def get_benign_label(dataset: str) -> int:
    dataset = dataset.lower()
    if dataset not in _BENIGN_LABEL:
        raise ValueError(f"Unknown dataset '{dataset}'. "
                         f"Known: {list(_BENIGN_LABEL)}")
    return _BENIGN_LABEL[dataset]


def get_valid_range(dataset: str):
    return _VALID_RANGE.get(dataset.lower(), (0.0, 1.0))


def infer_column_schema(X: np.ndarray,
                        n_unique_threshold: int = _N_UNIQUE_THRESHOLD):
    X = np.asarray(X, dtype=np.float64)
    n_features = X.shape[1]
    C_cont, C_cat = [], []
    for j in range(n_features):
        n_uniq = len(np.unique(X[:, j]))
        if n_uniq <= n_unique_threshold:
            C_cat.append(j)
        else:
            C_cont.append(j)
    return C_cont, C_cat


def print_schema(dataset: str, C_cont, C_cat):
    print(f"\n=== Column schema: {dataset} ===")
    print(f"  C_cont ({len(C_cont)} cols): {C_cont[:20]}{'...' if len(C_cont) > 20 else ''}")
    print(f"  C_cat  ({len(C_cat)} cols): {C_cat[:40]}{'...' if len(C_cat) > 40 else ''}")
    print(f"  total features: {len(C_cont) + len(C_cat)}")
    print(f"  benign label:   {get_benign_label(dataset)}")
    print(f"  valid range:    {get_valid_range(dataset)}")
    print()
