import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_ROOT = os.path.join(HERE, '..', 'toniot')
NORMAL_LABEL_MULTICLASS = 5


def remap_split(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(src_dir, '*.npz'))):
        d = np.load(f, allow_pickle=True)
        data = d['data'].item()
        x, y = data['x'], data['y']
        y_bin = np.where(y == NORMAL_LABEL_MULTICLASS, 0, 1).astype(y.dtype)
        out = os.path.join(dst_dir, os.path.basename(f))
        np.savez(out, data=np.array({'x': x, 'y': y_bin}, dtype=object))


def generate(alphas):
    for alpha in alphas:
        src = os.path.join(SRC_ROOT, f'dir-{alpha}-noniid')
        if not os.path.isdir(src):
            print(f"  [skip] {src} does not exist")
            continue
        dst = os.path.join(HERE, f'dir-{alpha}-noniid')
        remap_split(os.path.join(src, '0-attacked_train'), os.path.join(dst, '0-attacked_train'))
        remap_split(os.path.join(src, 'test'), os.path.join(dst, 'test'))

        with open(os.path.join(src, 'config.json')) as fh:
            cfg = json.load(fh)
        cfg['num_classes'] = 2
        cfg['classes'] = ['attack', 'normal']
        cfg['classes'] = ['normal(as 0)', 'attack(as 1)']
        cfg['derived_from'] = f'toniot/dir-{alpha}-noniid (label remap only, same partition)'
        with open(os.path.join(dst, 'config.json'), 'w') as fh:
            json.dump(cfg, fh, indent=2)

        n_clients = cfg['num_clients']
        tot0 = tot1 = 0
        for i in range(n_clients):
            npz = np.load(os.path.join(dst, '0-attacked_train', f'{i}.npz'), allow_pickle=True)
            yb = npz['data'].item()['y']
            tot0 += int((yb == 0).sum())
            tot1 += int((yb == 1).sum())
        print(f"alpha={alpha}: {n_clients} clients, train normal(0)={tot0} attack(1)={tot1}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--alphas', type=float, nargs='+', default=[0.1, 0.5, 1.0])
    args = p.parse_args()
    generate(args.alphas)
    print("Done.")
