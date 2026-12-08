import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = os.path.dirname(HERE)
sys.path.insert(0, SYSTEM)
from flcore.trainmodel.models import RPZ

DATA = os.path.join(os.path.dirname(SYSTEM), 'dataset', 'nb_iot', 'dir-0.1-noniid', 'test')
N_ONLINE, BATCH, REPS = 5000, 1024, 5


def load():
    xs = []
    for f in sorted(glob.glob(os.path.join(DATA, '*.npz'))):
        d = np.load(f, allow_pickle=True)['data'].tolist()
        xs.append(np.asarray(d['x'], dtype=np.float32))
    return torch.from_numpy(np.concatenate(xs))


def paths(model, x):
    with torch.no_grad():
        z = model.encoder(x)
    mu, sd = z.mean(0), z.std(0, unbiased=False) + 1e-6
    return {'baseline': lambda b: model.predictor(model.encoder(b)),
            'feddrs': lambda b: model.predictor((model.encoder(b) - mu) / sd)}


def online(f, x):
    torch.set_num_threads(1)
    xs = [x[i:i + 1] for i in range(N_ONLINE)]
    with torch.no_grad():
        for b in xs[:500]:
            f(b)
        ts = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            for b in xs:
                f(b)
            ts.append((time.perf_counter() - t0) / N_ONLINE)
    return float(np.median(ts))


def batched(f, x):
    torch.set_num_threads(os.cpu_count())
    bs = list(torch.split(x, BATCH))
    with torch.no_grad():
        f(bs[0])
        ts = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            for b in bs:
                f(b)
            ts.append((time.perf_counter() - t0) / len(x))
    return float(np.median(ts))


def main():
    torch.manual_seed(0)
    x = load()
    model = RPZ(x.shape[1], 3).eval()
    out = {'n_test_samples': int(len(x)), 'n_features': int(x.shape[1])}
    for name, f in paths(model, x).items():
        out[name] = {'online_us': online(f, x) * 1e6, 'batched_us': batched(f, x) * 1e6}
        print(f"{name:9s} online {out[name]['online_us']:7.2f} us/sample   "
              f"batched {out[name]['batched_us']:6.3f} us/sample")
    json.dump(out, open(os.path.join(HERE, 'jnca_inference_time.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
