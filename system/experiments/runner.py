import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.configs import (
    make_args, make_exp_config,
    DATASET_CONFIG, DEFAULT_SEEDS, DEFAULT_ALPHA, DEFAULT_MALICIOUS_RATIO,
    DEFAULT_FLIP_RATE, DEFAULT_ROUNDS, DEFAULT_CLIENTS,
)
from flcore.servers.serverExp import FedExp


def run_one(
    dataset: str,
    variant: str,
    attack_type: str,
    seed: int = 0,
    nu: float = 0.5,
    delta: float = 2.0,
    t_onset: int = None,
    flip_onset: int = 0,
    px_mode: str = 'pc1',
    malicious_ratio: float = DEFAULT_MALICIOUS_RATIO,
    flip_rate: float = DEFAULT_FLIP_RATE,
    malicious_ids: list = None,
    alpha: float = DEFAULT_ALPHA,
    data_type: str = 'noniid',
    global_rounds: int = DEFAULT_ROUNDS,
    num_clients: int = DEFAULT_CLIENTS,
    local_steps: int = 5,
    batch_size: int = 32,
    lr: float = 0.001,
    drift_mode: str = 'full',
    drift_tau: float = 1.0,
    weight_floor: float = 0.0,
    drift_size_weight: float = 0.0,
    ditto_lambda: float = 1.0,
    trusted_source: str = 'test',
    trusted_frac: float = 0.1,
    trusted_max_stimulus: int = 1000,
    device: str = 'cpu',
    snapshot_every: int = 10,
    verbose: bool = True,
) -> dict:
    cfg = DATASET_CONFIG[dataset.lower()]
    if t_onset is None:
        t_onset = cfg['t_onset']

    torch.manual_seed(seed)
    np.random.seed(seed)

    args = make_args(
        dataset=dataset,
        num_clients=num_clients,
        global_rounds=global_rounds,
        local_steps=local_steps,
        batch_size=batch_size,
        lr=lr,
        alpha=alpha,
        data_type=data_type,
        device=device,
    )

    exp_cfg = make_exp_config(
        variant=variant,
        attack_type=attack_type,
        seed=seed,
        nu=nu,
        delta=delta,
        t_onset=t_onset,
        flip_onset=flip_onset,
        px_mode=px_mode,
        malicious_ratio=malicious_ratio,
        flip_rate=flip_rate,
        drift_mode=drift_mode,
        drift_tau=drift_tau,
        snapshot_every=snapshot_every,
    )
    exp_cfg['weight_floor'] = weight_floor
    exp_cfg['drift_size_weight'] = drift_size_weight
    exp_cfg['ditto_lambda'] = ditto_lambda
    exp_cfg['trusted_source'] = trusted_source
    exp_cfg['trusted_frac'] = trusted_frac
    exp_cfg['trusted_max_stimulus'] = trusted_max_stimulus
    if malicious_ids is not None:
        exp_cfg['malicious_ids'] = set(malicious_ids)

    server = FedExp(args, times=seed, exp_config=exp_cfg)
    server.train()
    server.save_results()

    return {
        'dataset':       dataset,
        'variant':       variant,
        'attack_type':   attack_type,
        'seed':          seed,
        'nu':            nu,
        'delta':         delta,
        't_onset':       t_onset,
        'flip_onset':    flip_onset,
        'px_mode':       px_mode,
        'malicious_ratio': malicious_ratio,
        'flip_rate':     flip_rate,
        'best_f1':       max(server.rs_test_f1)  if server.rs_test_f1  else float('nan'),
        'best_acc':      max(server.rs_test_acc) if server.rs_test_acc else float('nan'),
        'best_recall':   max(server.rs_test_recall) if server.rs_test_recall else float('nan'),
        'best_precision':max(server.rs_test_precision) if server.rs_test_precision else float('nan'),
        'result_path':   server.result_path,
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Run one FedDRS experiment')
    p.add_argument('--dataset',      required=True,
                   choices=list(DATASET_CONFIG))
    p.add_argument('--variant',      required=True,
                   choices=sorted(FedExp._CLIENT_CLS))
    p.add_argument('--attack_type',  default='none',
                   choices=['none', 'label_flip', 'px_inject', 'both'])
    p.add_argument('--seed',         type=int, default=0)
    p.add_argument('--nu',           type=float, default=0.5)
    p.add_argument('--delta',        type=float, default=2.0)
    p.add_argument('--t_onset',      type=int,   default=None)
    p.add_argument('--px_mode',      default='pc1')
    p.add_argument('--malicious_ratio', type=float, default=DEFAULT_MALICIOUS_RATIO)
    p.add_argument('--flip_rate',    type=float, default=DEFAULT_FLIP_RATE)
    p.add_argument('--alpha',        type=float, default=DEFAULT_ALPHA)
    p.add_argument('--rounds',       type=int,   default=DEFAULT_ROUNDS)
    p.add_argument('--clients',      type=int,   default=DEFAULT_CLIENTS)
    p.add_argument('--local_steps',  type=int,   default=5)
    p.add_argument('--batch_size',   type=int,   default=32)
    p.add_argument('--lr',           type=float, default=0.001)
    p.add_argument('--drift_mode',   default='full',
                   choices=['uniform','temporal','consensus','classcond','full'])
    p.add_argument('--drift_tau',    type=float, default=1.0)
    p.add_argument('--ditto_lambda', type=float, default=1.0)
    p.add_argument('--trusted_source', default='test')
    p.add_argument('--trusted_frac', type=float, default=0.1)
    p.add_argument('--trusted_max_stimulus', type=int, default=1000)
    p.add_argument('--device',       default='cpu')
    p.add_argument('--snapshot_every', type=int, default=10)
    args = p.parse_args()

    result = run_one(
        dataset=args.dataset,
        variant=args.variant,
        attack_type=args.attack_type,
        seed=args.seed,
        nu=args.nu,
        delta=args.delta,
        t_onset=args.t_onset,
        px_mode=args.px_mode,
        malicious_ratio=args.malicious_ratio,
        flip_rate=args.flip_rate,
        alpha=args.alpha,
        global_rounds=args.rounds,
        num_clients=args.clients,
        local_steps=args.local_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        drift_mode=args.drift_mode,
        drift_tau=args.drift_tau,
        ditto_lambda=args.ditto_lambda,
        trusted_source=args.trusted_source,
        trusted_frac=args.trusted_frac,
        trusted_max_stimulus=args.trusted_max_stimulus,
        device=args.device,
        snapshot_every=args.snapshot_every,
    )

    print(f"\nResult: best_f1={result['best_f1']:.4f}  "
          f"best_acc={result['best_acc']:.4f}  "
          f"saved to {result['result_path']}")
