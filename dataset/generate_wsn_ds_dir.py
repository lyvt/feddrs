import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

sys.modules.setdefault('ujson', json)
from utils.dataset_utils import separate_data, split_data

NUM_CLIENTS = 20
CSV = 'WSN-DS/WSN-DS.csv'
OUT = 'wsn_ds/'
ID_COLS = ['id', 'Time', 'who CH']
LABEL = 'Attack type'


def load(keep_duplicates):
    df = pd.read_csv(CSV)
    df.columns = [c.strip() for c in df.columns]
    df = df.drop(columns=ID_COLS)
    n0 = len(df)
    if not keep_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    print(f'rows: {n0} -> {len(df)} after dropping duplicates' if not keep_duplicates else f'rows: {n0}')
    le = LabelEncoder()
    y = le.fit_transform(df[LABEL].astype(str))
    features = [c for c in df.columns if c != LABEL]
    X = MinMaxScaler().fit_transform(df[features].to_numpy(dtype=np.float64))
    classes = list(le.classes_)
    print('features:', features)
    print('classes:', {i: c for i, c in enumerate(classes)})
    print('class counts:', dict(zip(classes, np.bincount(y).tolist())))
    return X, y, features, classes


def generate(alpha, keep_duplicates):
    random.seed(1)
    np.random.seed(1)
    X, y, features, classes = load(keep_duplicates)
    out_dir = os.path.join(OUT, f'dir-{alpha}-noniid')
    train_path = os.path.join(out_dir, '0-attacked_train')
    test_path = os.path.join(out_dir, 'test')
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)

    Xc, yc, statistic = separate_data((X, y), NUM_CLIENTS, len(classes), niid=True, balance=True,
                                      partition='dir', alpha=alpha)
    train_data, test_data = split_data(Xc, yc)
    for i, d in enumerate(train_data):
        with open(os.path.join(train_path, f'{i}.npz'), 'wb') as f:
            np.savez_compressed(f, data=d)
    for i, d in enumerate(test_data):
        with open(os.path.join(test_path, f'{i}.npz'), 'wb') as f:
            np.savez_compressed(f, data=d)
    config = {
        'num_clients': NUM_CLIENTS, 'num_classes': len(classes), 'non_iid': True, 'balance': True,
        'partition': 'dir', 'alpha': alpha, 'seed': 1, 'n_features': len(features),
        'features': features, 'classes': classes, 'dropped_duplicates': not keep_duplicates,
        'Size of samples for labels in clients': statistic,
    }
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config, f)
    print(f'saved {out_dir}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--alphas', type=float, nargs='+', default=[0.1, 0.5])
    p.add_argument('--keep_duplicates', action='store_true')
    args = p.parse_args()
    for a in args.alphas:
        generate(a, args.keep_duplicates)
