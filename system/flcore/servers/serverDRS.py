import copy
import csv
import os
import pickle
import random
import time

import numpy as np
import torch

from flcore.clients.clientDRS import ClientDRS
from utils.data_utils import read_client_data
from utils.drift_metrics import (
    compute_temporal_drift,
    compute_marginal_deviation,
    compute_class_separation_score,
    compute_class_conditional_deviation,
    detection_auroc,
    compute_drift_weights,
)


def _fmt(x):
    if x is None:
        return 'nan'
    try:
        if np.isnan(float(x)):
            return 'nan'
    except (TypeError, ValueError):
        return 'nan'
    return f'{float(x):.6f}'


class FedDRS(object):

    def __init__(self, args, times):
        self.device = args.device
        self.poison_attack = args.poison_attack
        self.dataset = args.dataset
        self.global_rounds = args.global_rounds
        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = args.random_join_ratio
        self.join_clients = int(self.num_clients * self.join_ratio)

        self.clients = []
        self.selected_clients = []
        self.uploaded_ids = []
        self.uploaded_models = []
        self.uploaded_stats = []

        self.algo = args.algorithm
        self.rs_train_loss = []
        self.rs_test_acc = []
        self.rs_test_f1 = []
        self.rs_test_precision = []
        self.rs_test_recall = []

        self.times = times
        self.pat = args.patition
        self.alpha = args.alpha_dir
        self.data_type = args.data_type

        self.drift_mode = getattr(args, 'drift_mode', 'full')
        self.drift_tau = getattr(args, 'drift_tau', 1.0)
        self.min_class_count = getattr(args, 'min_class_count', 10)
        self.min_clients_per_class = getattr(args, 'min_clients_per_class', 3)
        self.weight_floor = getattr(args, 'weight_floor', 0.0)
        self.distance = getattr(args, 'distance', 'euclidean')
        self.channel_C_aggregate = getattr(args, 'channel_C_aggregate', 'mean')

        self._prev_z = {}
        self._anchor_z = {}
        self.ANCHOR_ROUND = 3

        self.set_clients(args, ClientDRS)
        self.global_model = copy.deepcopy(args.model)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print(f"Algorithm: {self.algo}  Dataset: {self.dataset}")
        print(f"Drift mode: {self.drift_mode}  tau: {self.drift_tau}  "
              f"distance: {self.distance}")
        print("Finished creating server and clients.")

        self.train_losses = {i: [] for i in range(self.num_clients)}
        self.budget = []
        self.model_list = {}

        self.resume_from = getattr(args, 'resume_from', '') or ''
        self.start_round = 0
        self.run_config = {
            'algorithm': self.algo, 'dataset': self.dataset, 'alpha': self.alpha,
            'learning_rate': args.local_learning_rate, 'seed': getattr(args, 'seed', None),
            'num_clients': self.num_clients, 'local_steps': args.local_steps,
            'batch_size': args.batch_size, 'poison_attack': self.poison_attack,
            'drift_mode': self.drift_mode, 'drift_tau': self.drift_tau,
            'min_class_count': self.min_class_count, 'distance': self.distance,
        }

        if self.resume_from:
            self.result_path = os.path.dirname(os.path.abspath(self.resume_from))
        else:
            self.result_path = os.path.join(
                '..', f'results-{self.pat}-{self.alpha}-attack-{self.poison_attack}',
                self.dataset, self.data_type, self.algo,
                time.strftime("%Y%m%d-%H%M%S") + f'-{os.getpid()}',
            )
            os.makedirs(self.result_path, exist_ok=False)

        self.log_file = f"{self.result_path}/tracking.log"
        self._drift_trace_path = f"{self.result_path}/drift_trace.csv"
        self._auroc_path = f"{self.result_path}/detection_auroc.csv"
        if self.resume_from:
            self._load_checkpoint(self.resume_from)
            with open(self.log_file, 'a') as f:
                f.write(f"\n=== Resumed from {self.resume_from} at round {self.start_round}, "
                        f"target {self.global_rounds} rounds ===\n\n")
        else:
            with open(self.log_file, 'w') as f:
                f.write(f"Algorithm: {self.algo}\nDataset: {self.dataset}\n"
                        f"Drift mode: {self.drift_mode}  tau: {self.drift_tau}\n\n")
            self._init_csv_headers()


    def _init_csv_headers(self):
        with open(self._drift_trace_path, 'w', newline='') as f:
            csv.writer(f).writerow(
                ['round', 'client_id', 'is_unreliable',
                 'T', 'G', 'A', 'C', 'd', 'beta'])
        with open(self._auroc_path, 'w', newline='') as f:
            csv.writer(f).writerow(
                ['round', 'auroc_T', 'auroc_G', 'auroc_A', 'auroc_C', 'auroc_combined'])

    def set_clients(self, args, clientObj):
        for i in range(self.num_clients):
            poison_str = str(self.poison_attack)
            train_data = read_client_data(self.dataset, i, partition=self.pat,
                                           alpha=self.alpha, data_type='train',
                                           poison_attack=poison_str)
            test_data = read_client_data(self.dataset, i, partition=self.pat,
                                          alpha=self.alpha, data_type='test',
                                          poison_attack=poison_str)
            client = clientObj(args=args, id=i,
                               train_samples=len(train_data),
                               test_samples=len(test_data))
            self.clients.append(client)


    def train(self):
        for epoch in range(self.start_round, self.global_rounds + 1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.send_models()

            print(f"\n------------- Round {epoch} -------------")
            with open(self.log_file, 'a') as f:
                f.write(f"------------- Round {epoch} -------------\n")

            print("Evaluate global model")
            self.evaluate()

            for client in self.selected_clients:
                client.train()

            self.model_list[epoch] = (
                [self.global_model] + [c.model for c in self.clients]
            )

            self.receive_models()
            self.aggregate_parameters(epoch)

            self.budget.append(time.time() - s_t)
            print(f'Time: {self.budget[-1]:.2f}s')

        print(f"\nAlgorithm: {self.algo}  Dataset: {self.dataset}")
        print("Best performance metrics")
        if self.rs_test_acc:
            print(f"  acc: {max(self.rs_test_acc):.4f}  "
                  f"f1: {max(self.rs_test_f1):.4f}  "
                  f"recall: {max(self.rs_test_recall):.4f}  "
                  f"precision: {max(self.rs_test_precision):.4f}")
        avg_t = sum(self.budget[1:]) / max(len(self.budget[1:]), 1)
        print(f"  Avg round time: {avg_t:.2f}s")

        self.save_results()
        self._save_checkpoint(next_round=self.global_rounds + 1)


    def select_clients(self):
        if self.random_join_ratio:
            n = int(np.random.choice(
                range(self.join_clients, self.num_clients + 1), 1)[0])
        else:
            n = self.join_clients
        return list(np.random.choice(self.clients, n, replace=False))

    def send_models(self):
        for client in self.selected_clients:
            client.set_parameters(self.global_model)

    def receive_models(self):
        self.uploaded_ids = []
        self.uploaded_models = []
        self.uploaded_stats = []
        for client in self.selected_clients:
            stats = client.compute_latent_statistics()
            self.uploaded_ids.append(client.id)
            self.uploaded_models.append(client.model)
            self.uploaded_stats.append(stats)


    def aggregate_parameters(self, current_round: int):
        n = len(self.uploaded_ids)
        assert n > 0

        T = np.array([
            compute_temporal_drift(
                s['z_k'] if s else None,
                self._prev_z.get(cid),
            )
            for cid, s in zip(self.uploaded_ids, self.uploaded_stats)
        ])
        for cid, s in zip(self.uploaded_ids, self.uploaded_stats):
            if s is not None:
                self._prev_z[cid] = s['z_k'].copy()

        if self.drift_mode == 'anchored':
            for i, (cid, s) in enumerate(zip(self.uploaded_ids, self.uploaded_stats)):
                if s is None:
                    continue
                if current_round == self.ANCHOR_ROUND:
                    self._anchor_z[cid] = s['z_k'].copy()
                if current_round > self.ANCHOR_ROUND and cid in self._anchor_z:
                    a, z = self._anchor_z[cid], s['z_k']
                    T[i] = 1.0 - float(np.dot(z, a) / (np.linalg.norm(z) * np.linalg.norm(a) + 1e-12))

        valid_idx = [i for i, s in enumerate(self.uploaded_stats) if s is not None]
        G = np.full(n, np.nan)
        if len(valid_idx) >= 2:
            zk_valid = [self.uploaded_stats[i]['z_k'] for i in valid_idx]
            nk_valid = [self.uploaded_stats[i]['n_k'] for i in valid_idx]
            G_valid = compute_marginal_deviation(zk_valid, sample_counts=nk_valid)
            for local_i, global_i in enumerate(valid_idx):
                G[global_i] = G_valid[local_i]

        A = np.array([
            compute_class_separation_score(
                s['class_centroids'], s['class_spreads'],
                class_counts=s['class_counts'],
                min_class_count=self.min_class_count,
                distance=self.distance,
            ) if s is not None else np.nan
            for s in self.uploaded_stats
        ])

        C = np.full(n, np.nan)
        if len(valid_idx) >= self.min_clients_per_class:
            stats_for_C = [
                {
                    'class_centroids': self.uploaded_stats[i]['class_centroids'],
                    'class_counts':    self.uploaded_stats[i]['class_counts'],
                }
                for i in valid_idx
            ]
            C_valid = compute_class_conditional_deviation(
                stats_for_C,
                min_clients_per_class=self.min_clients_per_class,
                aggregate=self.channel_C_aggregate,
                distance=self.distance,
            )
            for local_i, global_i in enumerate(valid_idx):
                C[global_i] = C_valid[local_i]

        beta, d = compute_drift_weights(
            T, G, A, C,
            mode='temporal' if self.drift_mode == 'anchored' else self.drift_mode,
            tau=self.drift_tau,
            weight_floor=self.weight_floor,
        )

        is_unreliable = [
            int(self.clients[self._client_index(cid)].is_unreliable)
            for cid in self.uploaded_ids
        ]

        self._log_drift_trace(current_round, T, G, A, C, d, beta, is_unreliable)
        self._log_detection_auroc(current_round, T, G, A, C, beta, is_unreliable)

        for p in self.global_model.encoder.parameters():
            p.data.zero_()
        for p in self.global_model.decoder.parameters():
            p.data.zero_()

        for w, cm in zip(beta, self.uploaded_models):
            for gp, cp in zip(self.global_model.encoder.parameters(),
                               cm.encoder.parameters()):
                gp.data.add_(cp.data * w)
            for gp, cp in zip(self.global_model.decoder.parameters(),
                               cm.decoder.parameters()):
                gp.data.add_(cp.data * w)

        with open(self.log_file, 'a') as f:
            f.write(f"Drift mode={self.drift_mode}  aggregation weights:\n")
            for i, (cid, b) in enumerate(zip(self.uploaded_ids, beta)):
                unrel = is_unreliable[i]
                f.write(f"  Client {cid:3d} [unrel={unrel}]  "
                        f"T={_fmt(T[i])}  G={_fmt(G[i])}  "
                        f"A={_fmt(A[i])}  C={_fmt(C[i])}  "
                        f"d={_fmt(d[i])}  beta={b:.4f}\n")


    def _log_drift_trace(self, rnd, T, G, A, C, d, beta, is_unreliable):
        with open(self._drift_trace_path, 'a', newline='') as f:
            w = csv.writer(f)
            for i, cid in enumerate(self.uploaded_ids):
                w.writerow([
                    rnd, cid, is_unreliable[i],
                    _fmt(T[i]), _fmt(G[i]), _fmt(A[i]), _fmt(C[i]),
                    _fmt(d[i]), _fmt(beta[i]),
                ])

    def _log_detection_auroc(self, rnd, T, G, A, C, beta, is_unreliable):
        auroc_T = detection_auroc(T, is_unreliable)
        auroc_G = detection_auroc(G, is_unreliable)
        auroc_A = detection_auroc(A, is_unreliable)
        auroc_C = detection_auroc(C, is_unreliable)
        auroc_comb = detection_auroc(-np.asarray(beta), is_unreliable)
        with open(self._auroc_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                rnd,
                _fmt(auroc_T), _fmt(auroc_G), _fmt(auroc_A),
                _fmt(auroc_C), _fmt(auroc_comb),
            ])

    def _client_index(self, client_id):
        for idx, c in enumerate(self.clients):
            if c.id == client_id:
                return idx
        raise ValueError(f"Client id {client_id} not found")


    def test_metrics(self):
        total_acc, total_f1, total_recall, total_precision = [], [], [], []
        num_samples = 0

        print('Performance Metrics')
        with open(self.log_file, 'a') as f:
            f.write('Performance Metrics\n')

        for c in self.selected_clients:
            acc, prec, rec, f1, ns = c.test_metrics()
            print(f'  Client {c.id:3d}: acc={acc:.4f}  prec={prec:.4f}  '
                  f'rec={rec:.4f}  f1={f1:.4f}')
            with open(self.log_file, 'a') as f_:
                f_.write(f'  Client {c.id}: acc={acc:.4f}  prec={prec:.4f}  '
                         f'rec={rec:.4f}  f1={f1:.4f}\n')
            total_acc.append(acc * ns)
            total_f1.append(f1 * ns)
            total_recall.append(rec * ns)
            total_precision.append(prec * ns)
            num_samples += ns

        return total_acc, total_f1, total_recall, total_precision, num_samples

    def train_metrics(self):
        num_samples, losses = [], []
        print("Train Loss")
        with open(self.log_file, 'a') as f:
            f.write('Train Loss\n')

        for c in self.selected_clients:
            list_loss = c.train_metrics()
            if not list_loss:
                continue
            loss_mean = float(np.mean(list_loss))
            self.train_losses[c.id].append(loss_mean)
            print(f'  Client {c.id:3d}: loss={loss_mean:.4f}')
            with open(self.log_file, 'a') as f_:
                f_.write(f'  Client {c.id}: loss={loss_mean:.4f}\n')
            num_samples.append(len(list_loss))
            losses.extend(list_loss)

        return num_samples, losses

    def evaluate(self):
        stats_train = self.train_metrics()
        if stats_train[0]:
            train_loss = sum(stats_train[1]) / sum(stats_train[0])
        else:
            train_loss = float('nan')
        self.rs_train_loss.append(train_loss)

        stats_test = self.test_metrics()
        total_n = stats_test[4]
        if total_n == 0:
            return

        test_acc = sum(stats_test[0]) / total_n
        test_f1 = sum(stats_test[1]) / total_n
        test_recall = sum(stats_test[2]) / total_n
        test_precision = sum(stats_test[3]) / total_n

        self.rs_test_acc.append(test_acc)
        self.rs_test_f1.append(test_f1)
        self.rs_test_precision.append(test_precision)
        self.rs_test_recall.append(test_recall)

        msg = (f"\nAlgorithm: {self.algo}  Dataset: {self.dataset}\n"
               f"  train loss: {train_loss:.4f}\n"
               f"  test  acc:  {test_acc:.4f}  f1: {test_f1:.4f}  "
               f"recall: {test_recall:.4f}  precision: {test_precision:.4f}\n")
        print(msg)
        with open(self.log_file, 'a') as f:
            f.write(msg)


    def save_results(self):
        payload = {
            'acc': self.rs_test_acc,
            'f1': self.rs_test_f1,
            'recall': self.rs_test_recall,
            'precision': self.rs_test_precision,
            'loss': self.train_losses,
        }
        with open(f'{self.result_path}/metrics_results.pkl', 'wb') as f:
            pickle.dump(payload, f)
        with open(f'{self.result_path}/models.pkl', 'wb') as f:
            pickle.dump(self.model_list, f)


    def _save_checkpoint(self, next_round):
        ckpt = {
            'next_round': next_round,
            'config': self.run_config,
            'global_model': self.global_model.state_dict(),
            'clients': [{
                'model': c.model.state_dict(),
                'opt_representer': c.opt_representer.state_dict(),
                'opt_predictor': c.opt_predictor.state_dict(),
            } for c in self.clients],
            'prev_z': self._prev_z,
            'anchor_z': self._anchor_z,
            'metrics': {
                'acc': self.rs_test_acc, 'f1': self.rs_test_f1,
                'recall': self.rs_test_recall, 'precision': self.rs_test_precision,
                'train_loss': self.rs_train_loss, 'train_losses': self.train_losses,
                'budget': self.budget,
            },
            'rng': {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(),
                    'python': random.getstate()},
        }
        torch.save(ckpt, f'{self.result_path}/checkpoint.pt')

    def _load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        keys = ('algorithm', 'dataset', 'alpha', 'num_clients', 'poison_attack')
        mismatch = {k: (ckpt['config'].get(k), self.run_config[k])
                    for k in keys if ckpt['config'].get(k) != self.run_config[k]}
        if mismatch:
            raise ValueError(f"checkpoint {path} does not match this run: {mismatch}")
        if ckpt['next_round'] > self.global_rounds:
            raise ValueError(f"checkpoint already covers {ckpt['next_round'] - 1} rounds; "
                             f"set -gr above that to continue")
        self.global_model.load_state_dict(ckpt['global_model'])
        for c, st in zip(self.clients, ckpt['clients']):
            c.model.load_state_dict(st['model'])
            c.opt_representer.load_state_dict(st['opt_representer'])
            c.opt_predictor.load_state_dict(st['opt_predictor'])
        self._prev_z = ckpt['prev_z']
        self._anchor_z = ckpt.get('anchor_z', {})
        m = ckpt['metrics']
        self.rs_test_acc, self.rs_test_f1 = m['acc'], m['f1']
        self.rs_test_recall, self.rs_test_precision = m['recall'], m['precision']
        self.rs_train_loss, self.train_losses, self.budget = \
            m['train_loss'], m['train_losses'], m['budget']
        torch.set_rng_state(ckpt['rng']['torch'])
        np.random.set_state(ckpt['rng']['numpy'])
        random.setstate(ckpt['rng']['python'])
        self.start_round = ckpt['next_round']
