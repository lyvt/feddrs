import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, 'rawdata', 'train_test_network.csv')


def preprocess_toniot():
    print("=" * 60)
    print("Loading TON-IoT dataset ...")
    print("=" * 60)
    df = pd.read_csv(CSV_PATH)
    print("Original shape:", df.shape)

    df = df.replace("-", "Unknown")
    df = df.fillna("Unknown")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["type"])
    classes = list(label_encoder.classes_)
    print("\nClass mapping (this is the label used for training):")
    for i, c in enumerate(classes):
        print(f"  {i:2d} -> {c}")

    X = df.drop(columns=["label", "type"])
    categorical_cols = X.select_dtypes(include=["object"]).columns
    print("Categorical columns:", list(categorical_cols))
    for col in categorical_cols:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    X = X.astype(np.float32)
    X = MinMaxScaler().fit_transform(X)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    print("=" * 60)
    print(f"Samples={len(y)}  Features={X.shape[1]}  Classes={len(classes)}")
    print("=" * 60)
    return X, y, classes


def dirichlet_partition(y, num_clients, alpha, rng):
    classes = np.unique(y)
    client_data = [[] for _ in range(num_clients)]

    for k in classes:
        I_k = np.where(y == k)[0]
        p = rng.dirichlet(alpha * np.ones(num_clients))
        n_k = len(I_k)

        raw = p * n_k
        n_k_i = np.floor(raw).astype(int)
        shortfall = n_k - n_k_i.sum()
        if shortfall > 0:
            frac = raw - n_k_i
            top = np.argsort(-frac)[:shortfall]
            n_k_i[top] += 1

        rng.shuffle(I_k)
        splits = np.split(I_k, np.cumsum(n_k_i)[:-1])
        for i in range(num_clients):
            client_data[i].append(splits[i])

    return [np.concatenate(parts) if parts else np.array([], dtype=int)
            for parts in client_data]


def local_train_test_split(indices, rng, test_ratio=0.2):
    idx = indices.copy()
    rng.shuffle(idx)
    n_test = int(round(len(idx) * test_ratio))
    return idx[n_test:], idx[:n_test]


def save_client_npz(path, X, y, indices):
    x_c = X[indices]
    y_c = y[indices]
    np.savez(path, data=np.array({'x': x_c, 'y': y_c}, dtype=object))


def generate(alphas, num_clients, seed, data_type):
    X, y, classes = preprocess_toniot()
    rng = np.random.default_rng(seed)

    for alpha in alphas:
        out_dir = os.path.join(HERE, f'dir-{alpha}-{data_type}')
        train_dir = os.path.join(out_dir, '0-attacked_train')
        test_dir = os.path.join(out_dir, 'test')
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)

        client_indices = dirichlet_partition(y, num_clients, alpha, rng)

        label_summary = []
        for i, idx in enumerate(client_indices):
            train_idx, test_idx = local_train_test_split(idx, rng, test_ratio=0.2)
            save_client_npz(os.path.join(train_dir, f'{i}.npz'), X, y, train_idx)
            save_client_npz(os.path.join(test_dir, f'{i}.npz'), X, y, test_idx)
            counts = {int(c): int((y[train_idx] == c).sum()) for c in np.unique(y[train_idx])}
            label_summary.append(counts)
            print(f"  alpha={alpha} client {i:2d}: train={len(train_idx):6d} "
                  f"test={len(test_idx):5d} classes={sorted(counts.keys())}")

        config = {
            'num_clients': num_clients,
            'num_classes': len(classes),
            'n_features': int(X.shape[1]),
            'classes': classes,
            'alpha': alpha,
            'partition': 'dir',
            'seed': seed,
            'label_summary_per_client_train': label_summary,
        }
        with open(os.path.join(out_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
        print(f"Saved {out_dir} ({num_clients} clients)")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--alphas', type=float, nargs='+', default=[0.1, 0.5])
    p.add_argument('--num_clients', type=int, default=20)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--data_type', default='noniid')
    args = p.parse_args()
    generate(args.alphas, args.num_clients, args.seed, args.data_type)
    print("Done.")
