import argparse
from math import sqrt
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flcore.trainmodel.models import RPZ


DEFAULT_SEEDS          = [0, 1, 2]
DEFAULT_ALPHA          = 0.1
DEFAULT_MALICIOUS_RATIO = 0.25
DEFAULT_FLIP_RATE      = 0.3
DEFAULT_ROUNDS         = 50
DEFAULT_CLIENTS        = 20
DEFAULT_LOCAL_STEPS    = 5
DEFAULT_BATCH_SIZE     = 32
DEFAULT_LR             = 0.001


DATASET_CONFIG = {
    'nb_iot':  {'n_features': 115, 'num_classes': 3, 't_onset': 20},
    'nslkdd':  {'n_features': 122, 'num_classes': 5, 't_onset': 20},
    'bot_iot_old59': {'n_features': 34, 'num_classes': 5, 't_onset': 20},
    'toniot_binary': {'n_features': 42, 'num_classes': 2, 't_onset': 20},
    'wsn_ds': {'n_features': 15, 'num_classes': 5, 't_onset': 20},
}



def make_args(dataset: str,
              num_clients: int = DEFAULT_CLIENTS,
              global_rounds: int = DEFAULT_ROUNDS,
              local_steps: int = DEFAULT_LOCAL_STEPS,
              batch_size: int = DEFAULT_BATCH_SIZE,
              lr: float = DEFAULT_LR,
              alpha: float = DEFAULT_ALPHA,
              device: str = 'cpu',
              partition: str = 'dir',
              data_type: str = 'noniid',
              binary: int = 0,
              num_classes: int = None,
              ) -> argparse.Namespace:
    cfg = DATASET_CONFIG[dataset.lower()]
    n_features  = cfg['n_features']
    n_cls       = num_classes if num_classes is not None else cfg['num_classes']

    args = argparse.Namespace(
        dataset=dataset,
        num_clients=num_clients,
        global_rounds=global_rounds,
        local_steps=local_steps,
        batch_size=batch_size,
        local_learning_rate=lr,
        alpha_dir=alpha,
        device=device,
        patition=partition,
        data_type=data_type,
        join_ratio=1.0,
        random_join_ratio=False,
        binary=binary,
        num_classes=n_cls,
        poison_attack=0,
        algorithm='exp',
        drift_mode='full',
        drift_tau=1.0,
        min_class_count=10,
        min_clients_per_class=3,
        weight_floor=0.0,
        distance='euclidean',
        channel_C_aggregate='mean',
        freeze_encoder_for_predictor=True,
    )
    args.model = RPZ(n_features=n_features, num_classes=n_cls).to(device)
    return args


def make_exp_config(variant: str,
                    attack_type: str,
                    seed: int,
                    nu: float = 0.5,
                    delta: float = 2.0,
                    t_onset: int = 20,
                    flip_onset: int = 0,
                    px_mode: str = 'pc1',
                    malicious_ratio: float = DEFAULT_MALICIOUS_RATIO,
                    flip_rate: float = DEFAULT_FLIP_RATE,
                    drift_mode: str = 'full',
                    drift_tau: float = 1.0,
                    snapshot_every: int = 10,
                    min_benign_rows_for_malicious: int = 10,
                    ) -> dict:
    return {
        'variant':          variant,
        'attack_type':      attack_type,
        'seed':             seed,
        'nu':               nu,
        'delta':            delta,
        't_onset':          t_onset,
        'flip_onset':       flip_onset,
        'px_mode':          px_mode,
        'malicious_ratio':  malicious_ratio,
        'flip_rate':        flip_rate,
        'drift_mode':       drift_mode,
        'drift_tau':        drift_tau,
        'snapshot_every':   snapshot_every,
        'min_benign_rows_for_malicious': min_benign_rows_for_malicious,
    }
