import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from experiments.configs import make_args, DATASET_CONFIG

DATASETS = {'nslkdd': 'NSL-KDD', 'bot_iot_old59': 'Bot-IoT', 'nb_iot': 'N-BaIoT',
            'toniot_binary': 'TON_IoT', 'wsn_ds': 'WSN-DS'}
ROBUST = ['krum', 'trimmedmean', 'lfguard', 'fltrust', 'dprppfl', 'median', 'flame', 'foolsgold']
K, ROUNDS, B = 20, 50, 4


def count(module):
    return sum(p.numel() for p in module.parameters())


def main():
    out = {}
    for ds, label in DATASETS.items():
        m = make_args(dataset=ds).model
        enc, dec, pred = count(m.encoder), count(m.decoder), count(m.predictor)
        L = m.encoder[-2].out_features if hasattr(m.encoder[-2], 'out_features') else None
        if L is None:
            L = [mod for mod in m.encoder.modules() if hasattr(mod, 'out_features')][-1].out_features
        C = DATASET_CONFIG[ds]['num_classes']
        cost = {'feddrs': (enc + dec + L + 1, enc + dec),
                **{r: (enc + dec, enc + dec) for r in ROBUST},
                'fedper': (enc, enc), 'fedrep': (enc, enc),
                'fedgh': (C * L, pred), 'ditto': (enc + pred, enc + pred)}
        out[ds] = {'params': {'encoder': enc, 'decoder': dec, 'predictor': pred, 'latent': L,
                              'classes': C},
                   'values_per_client_round': {k: {'up': u, 'down': d} for k, (u, d) in cost.items()}}
        print(f'\n{label}: encoder {enc}, decoder {dec}, predictor {pred}, L = {L}, C = {C}')
        for k, (u, d) in cost.items():
            print(f'  {k:12s} up {u * B / 1024:8.2f} KB  down {d * B / 1024:8.2f} KB  '
                  f'total/run {(u + d) * B * K * ROUNDS / 2**20:7.2f} MB')
    json.dump(out, open(os.path.join(HERE, 'jnca_comm_cost.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
