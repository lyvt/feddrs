import copy
import csv
import json
import os
import pickle
import time

import numpy as np
import torch

from utils.data_utils import read_client_data
from utils.column_schema import infer_column_schema, print_schema, get_benign_label
from utils.drift_metrics import (
    compute_temporal_drift,
    compute_marginal_deviation,
    compute_class_separation_score,
    compute_class_conditional_deviation,
    detection_auroc,
    compute_drift_weights,
)
from flcore.clients.clientExp import (ClientRPZ_Exp, ClientDRS_Exp, ClientFedPer_Exp,
                                      ClientFedRep_Exp, ClientFedGH_Exp,
                                      ClientDRS_Sup_Exp, ClientDRS_SupFullShare_Exp,
                                      ClientDitto_Exp)

_ROBUST_VARIANTS = ('krum', 'trimmedmean', 'lfguard', 'fltrust',
                    'median', 'flame', 'foolsgold', 'flare')


def _fmt(x):
    if x is None:
        return 'nan'
    try:
        if np.isnan(float(x)):
            return 'nan'
    except (TypeError, ValueError):
        return str(x)
    return f'{float(x):.6f}'


class FedExp:

    _CLIENT_CLS = {
        'feddrs':      ClientDRS_Exp,
        'abl_sup_standard':   ClientDRS_SupFullShare_Exp,
        'abl_sup_decoupling': ClientDRS_Sup_Exp,
        'abl_decoupling': ClientDRS_Exp,
        'fedper':         ClientFedPer_Exp,
        'fedrep':         ClientFedRep_Exp,
        'fedgh':          ClientFedGH_Exp,
        'krum':        ClientRPZ_Exp,
        'trimmedmean': ClientRPZ_Exp,
        'lfguard':     ClientRPZ_Exp,
        'fltrust':     ClientRPZ_Exp,
        'dprppfl':     ClientRPZ_Exp,
        'median':      ClientRPZ_Exp,
        'flame':       ClientRPZ_Exp,
        'foolsgold':   ClientRPZ_Exp,
        'flare':       ClientRPZ_Exp,
        'ditto':       ClientDitto_Exp,
    }

    def __init__(self, args, times, exp_config):
        self.device = args.device
        self.dataset = args.dataset
        self.global_rounds = args.global_rounds
        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = getattr(args, 'random_join_ratio', False)
        self.join_clients = int(self.num_clients * self.join_ratio)
        self.batch_size = args.batch_size
        self.times = times
        self.pat = args.patition
        self.alpha = args.alpha_dir
        self.data_type = getattr(args, 'data_type', 'noniid')

        self.variant        = exp_config['variant']
        self.attack_type    = exp_config['attack_type']
        self.malicious_ids  = set(exp_config.get('malicious_ids', []))
        self.malicious_ratio = exp_config.get('malicious_ratio', 0.25)
        self.min_benign_rows_for_malicious = exp_config.get(
            'min_benign_rows_for_malicious', 10)
        self.flip_rate      = exp_config.get('flip_rate', 0.3)
        self.nu             = exp_config.get('nu', 0.5)
        self.delta          = exp_config.get('delta', 2.0)
        self.t_onset        = exp_config.get('t_onset', 20)
        self.flip_onset     = exp_config.get('flip_onset', 0)
        self.px_mode        = exp_config.get('px_mode', 'pc1')
        self.seed           = exp_config.get('seed', 0)
        self.snapshot_every = exp_config.get('snapshot_every', 10)

        self.drift_mode     = exp_config.get('drift_mode', 'full')
        self.drift_tau      = exp_config.get('drift_tau', 1.0)
        self.min_class_count= exp_config.get('min_class_count', 10)
        self.min_clients_per_class = exp_config.get('min_clients_per_class', 3)
        self.weight_floor   = exp_config.get('weight_floor', 0.0)
        self.drift_size_weight = float(exp_config.get('drift_size_weight', 0.0))
        self.distance      = exp_config.get('distance', 'euclidean')
        self.channel_C_aggregate = exp_config.get('channel_C_aggregate', 'mean')

        default_f = round(self.malicious_ratio * self.num_clients)
        self.krum_f = exp_config.get('krum_f', default_f)
        self.trim_beta = exp_config.get('trim_beta', default_f / max(1, self.num_clients))
        self.lfguard_num_remove = exp_config.get('lfguard_num_remove', default_f)
        self.lfguard_n_trust_per_client = exp_config.get('lfguard_n_trust_per_client', 10)
        self._trusted_svm = None

        self.fltrust_n_trust_per_client = exp_config.get('fltrust_n_trust_per_client', 10)
        self._trusted_X = None

        self.dprppfl_n_stimulus_per_client = exp_config.get('dprppfl_n_stimulus_per_client', 10)
        self._stimulus_X = None

        self.trusted_source = exp_config.get('trusted_source', 'test')
        self.trusted_frac = float(exp_config.get('trusted_frac', 0.1))
        self.trusted_max_stimulus = int(exp_config.get('trusted_max_stimulus', 1000))
        self._trusted_pool = None
        self.flare_nn_frac = float(exp_config.get('flare_nn_frac', 0.5))
        self.flare_tau = float(exp_config.get('flare_tau', 1.0))
        self._flare_initialized = False

        self.flame_lambda = exp_config.get('flame_lambda', 0.001)
        self._fg_history = {}
        self.ditto_lambda = float(exp_config.get('ditto_lambda', 1.0))

        if self.variant not in self._CLIENT_CLS:
            raise ValueError(f"Unknown variant '{self.variant}'")

        self.clients = []
        self.selected_clients = []
        self.uploaded_ids = []
        self.uploaded_models = []
        self.uploaded_stats = []
        self._prev_z = {}
        self._prev_z_raw = {}

        self.rs_test_acc = []
        self.rs_test_f1 = []
        self.rs_test_recall = []
        self.rs_test_precision = []
        self.rs_train_loss = []
        self.train_losses = {i: [] for i in range(self.num_clients)}

        self.global_model = copy.deepcopy(args.model)

        tag = f"{self.variant}_{self.attack_type}_s{self.seed}"
        self.result_path = os.path.join(
            '..', f'results-exp-{self.pat}-{self.alpha}',
            self.dataset, self.variant, self.attack_type,
            f'seed{self.seed}', f'{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}',
        )
        os.makedirs(self.result_path, exist_ok=False)

        self.log_file = f"{self.result_path}/tracking.log"
        self._client_log_path  = f"{self.result_path}/client_log.csv"
        self._global_log_path  = f"{self.result_path}/global_log.csv"
        self._snapshot_dir     = f"{self.result_path}/snapshots"
        os.makedirs(self._snapshot_dir, exist_ok=True)

        self._init_csv_headers()
        self._build_clients(args)
        if self.variant == 'ditto':
            for c in self.clients:
                c.ditto_lambda = self.ditto_lambda

        self._schema_printed = False
        self.budget = []
        self.timing = []
        self.model_list = {}

        with open(self.log_file, 'w') as f:
            f.write(f"FedExp | variant={self.variant} | dataset={self.dataset}\n"
                    f"attack={self.attack_type} | malicious_ratio={self.malicious_ratio}\n"
                    f"flip_rate={self.flip_rate} | nu={self.nu} | delta={self.delta} "
                    f"| t_onset={self.t_onset} | seed={self.seed}\n\n")

        print(f"\n[FedExp] variant={self.variant} attack={self.attack_type} "
              f"dataset={self.dataset} seed={self.seed}")
        print(f"  malicious: {sorted(self.malicious_ids)} "
              f"({len(self.malicious_ids)}/{self.num_clients})")


    def _build_clients(self, args):
        all_train_data = [
            read_client_data(self.dataset, i, partition=self.pat, alpha=self.alpha,
                              data_type='train', type=self.data_type, poison_attack='0')
            for i in range(self.num_clients)
        ]

        if not self.malicious_ids:
            n_mal = int(round(self.malicious_ratio * self.num_clients))
            if n_mal == 0:
                self.malicious_ids = set()
            else:
                benign_label = get_benign_label(self.dataset)
                benign_counts = []
                for data in all_train_data:
                    y = torch.stack([d[1] for d in data]).numpy()
                    benign_counts.append(int((y == benign_label).sum()))

                eligible = [i for i in range(self.num_clients)
                            if benign_counts[i] >= self.min_benign_rows_for_malicious]
                if len(eligible) < n_mal:
                    fallback = sorted(
                        (i for i in range(self.num_clients) if i not in eligible),
                        key=lambda i: -benign_counts[i]
                    )
                    n_short = n_mal - len(eligible)
                    print(f"[FedExp] WARNING: only {len(eligible)} clients have "
                          f">= {self.min_benign_rows_for_malicious} local benign "
                          f"rows, need {n_mal} for malicious_ratio="
                          f"{self.malicious_ratio}. Filling the remaining "
                          f"{n_short} malicious slot(s) with the "
                          f"least-insufficient clients by benign count "
                          f"(px_inject will not activate for them).")
                    eligible = eligible + fallback[:n_short]

                rng = np.random.default_rng(self.seed)
                self.malicious_ids = set(
                    rng.choice(eligible, n_mal, replace=False).tolist()
                )

        client_cls = self._CLIENT_CLS[self.variant]
        for i in range(self.num_clients):
            train_data = all_train_data[i]
            test_data = read_client_data(
                self.dataset, i, partition=self.pat, alpha=self.alpha,
                data_type='test', type=self.data_type, poison_attack='0')

            is_mal = (i in self.malicious_ids)
            ep = {
                'attack_type':  self.attack_type if is_mal else 'none',
                'is_malicious': is_mal,
                'flip_rate':    self.flip_rate,
                'nu':           self.nu,
                'delta':        self.delta,
                't_onset':      self.t_onset,
                'flip_onset':   self.flip_onset,
                'px_mode':      self.px_mode,
                'seed':         self.seed,
            }
            client = client_cls(
                args=args, id=i,
                train_samples=len(train_data),
                test_samples=len(test_data),
                exp_params=ep,
            )
            self.clients.append(client)

        c0 = self.clients[0]
        if hasattr(c0, '_C_cont'):
            print_schema(self.dataset, c0._C_cont, c0._C_cat)


    def _init_csv_headers(self):
        with open(self._client_log_path, 'w', newline='') as f:
            csv.writer(f).writerow([
                'seed', 'dataset', 'attack_type', 'alpha', 'malicious_ratio',
                'flip_rate', 'nu', 'delta', 't_onset',
                'variant', 'round', 'client_id', 'is_malicious',
                'z_norm', 'dz_norm', 'beta', 'local_f1',
            ])
        with open(self._global_log_path, 'w', newline='') as f:
            csv.writer(f).writerow(
                ['round', 'global_macro_f1_mean', 'representer_snapshot_saved'])


    def train(self):
        for epoch in range(self.global_rounds + 1):
            s_t = time.time()
            self.selected_clients = self._select_clients()
            if self.variant == 'flare' and not self._flare_initialized:
                self._flare_init_global()
            self._send_models()

            print(f"\n--- Round {epoch} ---")
            self.evaluate()

            t_clients = []
            for client in self.selected_clients:
                t0 = time.perf_counter()
                client.train_with_round(epoch)
                t_clients.append(time.perf_counter() - t0)

            self.model_list[epoch] = [self.global_model] + [c.model for c in self.clients]
            t0 = time.perf_counter()
            self._receive_models()
            self._aggregate(epoch)
            self.timing.append({'round': epoch, 'client_train_s': t_clients,
                                'server_s': time.perf_counter() - t0})

            self.budget.append(time.time() - s_t)
            print(f'  Time: {self.budget[-1]:.1f}s')

        print(f"\n[FedExp] Done. best_f1={max(self.rs_test_f1):.4f}")
        with open(f"{self.result_path}/timing.json", 'w') as f:
            json.dump(self.timing, f)
        self.save_results()

    def _select_clients(self):
        n = (np.random.choice(range(self.join_clients, self.num_clients + 1), 1)[0]
             if self.random_join_ratio else self.join_clients)
        return list(np.random.choice(self.clients, n, replace=False))

    def _send_models(self):
        for c in self.selected_clients:
            c.set_parameters(self.global_model)

    def _receive_models(self):
        self.uploaded_ids = []
        self.uploaded_models = []
        self.uploaded_stats = []
        for c in self.selected_clients:
            self.uploaded_ids.append(c.id)
            self.uploaded_models.append(c.model)
            if self.variant == 'fedgh':
                c.collect_protos()
            if self.variant == 'feddrs':
                self.uploaded_stats.append(c.compute_latent_statistics())
            else:
                z = self._compute_mean_z(c)
                self.uploaded_stats.append({'z_k': z, 'n_k': c.train_samples})

    def _train_gh_header(self):
        if not hasattr(self, '_gh_opt'):
            self._gh_opt = torch.optim.SGD(self.global_model.predictor.parameters(),
                                           lr=1.0)
        data = [(p.detach(), torch.tensor(c, dtype=torch.int64, device=p.device))
                for c_ in self.selected_clients for c, p in c_.protos.items()]
        loader = torch.utils.data.DataLoader(data, 8, drop_last=False, shuffle=True)
        self.global_model.predictor.train()
        for p, y in loader:
            loss = torch.nn.functional.cross_entropy(self.global_model.predictor(p), y)
            self._gh_opt.zero_grad()
            loss.backward()
            self._gh_opt.step()

    def _compute_mean_z(self, client):
        client.model.eval()
        zs = []
        with torch.no_grad():
            for x, _ in client.train_loader:
                x = x.to(self.device)
                zs.append(client.model.encoder(x).cpu().numpy())
        if not zs:
            return None
        return np.concatenate(zs, axis=0).mean(axis=0)


    def _aggregate(self, rnd: int):
        n = len(self.uploaded_ids)

        T = np.array([
            compute_temporal_drift(
                s['z_k'] if s else None,
                self._prev_z.get(cid)
            )
            for cid, s in zip(self.uploaded_ids, self.uploaded_stats)
        ])
        for cid, s in zip(self.uploaded_ids, self.uploaded_stats):
            if s is not None:
                self._prev_z[cid] = s['z_k'].copy()
        if self.variant in ('fedper', 'fedrep', 'fedgh', 'ditto'):
            n_k = np.array([s['n_k'] if s else 0 for s in self.uploaded_stats], dtype=np.float64)
            beta = n_k / n_k.sum() if n_k.sum() > 0 else np.ones(n) / n
            G = A = C = np.full(n, np.nan)
            d_combined = np.zeros(n)

        elif self.variant in ('abl_decoupling', 'abl_sup_standard', 'abl_sup_decoupling'):
            beta = np.ones(n) / n
            G = A = C = np.full(n, np.nan)
            d_combined = np.zeros(n)

        elif self.variant == 'krum':
            beta = self._krum_beta(n)
            G = A = C = np.full(n, np.nan)
            d_combined = T

        elif self.variant == 'trimmedmean':
            beta = np.full(n, np.nan)
            G = A = C = np.full(n, np.nan)
            d_combined = T

        elif self.variant == 'lfguard':
            beta = self._lfguard_beta(n)
            G = A = C = np.full(n, np.nan)
            d_combined = T

        elif self.variant == 'dprppfl':
            beta = self._dprppfl_beta(n)
            G = A = C = np.full(n, np.nan)
            d_combined = T

        elif self.variant == 'flare':
            beta = self._flare_beta(n)
            G = A = C = np.full(n, np.nan)
            d_combined = T

        elif self.variant == 'fltrust':
            beta = np.full(n, np.nan)
            G = A = C = np.full(n, np.nan)
            d_combined = T

        elif self.variant in ('median', 'flame'):
            beta = np.full(n, np.nan)
            G = A = C = np.full(n, np.nan)
            d_combined = T

        elif self.variant == 'foolsgold':
            beta = self._foolsgold_beta(n)
            G = A = C = np.full(n, np.nan)
            d_combined = T

        else:
            valid_idx = [i for i, s in enumerate(self.uploaded_stats)
                         if s is not None]
            G = np.full(n, np.nan)
            if len(valid_idx) >= 2:
                zk_v = [self.uploaded_stats[i]['z_k'] for i in valid_idx]
                nk_v = [self.uploaded_stats[i]['n_k'] for i in valid_idx]
                Gv = compute_marginal_deviation(zk_v, sample_counts=nk_v)
                for li, gi in enumerate(valid_idx):
                    G[gi] = Gv[li]

            A = np.array([
                compute_class_separation_score(
                    s['class_centroids'], s['class_spreads'],
                    class_counts=s['class_counts'],
                    min_class_count=self.min_class_count,
                    distance=self.distance,
                ) if s else np.nan
                for s in self.uploaded_stats
            ])

            C = np.full(n, np.nan)
            if len(valid_idx) >= self.min_clients_per_class:
                stats_C = [{'class_centroids': self.uploaded_stats[i]['class_centroids'],
                             'class_counts':    self.uploaded_stats[i]['class_counts']}
                            for i in valid_idx]
                Cv = compute_class_conditional_deviation(
                    stats_C,
                    min_clients_per_class=self.min_clients_per_class,
                    aggregate=self.channel_C_aggregate,
                    distance=self.distance,
                )
                for li, gi in enumerate(valid_idx):
                    C[gi] = Cv[li]

            beta, d_combined = compute_drift_weights(
                T, G, A, C,
                mode=self.drift_mode,
                tau=self.drift_tau,
                weight_floor=self.weight_floor,
            )
            if self.drift_size_weight:
                n_k = np.array([s['n_k'] if s else 0 for s in self.uploaded_stats], dtype=np.float64)
                if n_k.sum() > 0:
                    w = n_k ** self.drift_size_weight
                    beta = beta * w / (beta * w).sum()

        local_f1s = [c.get_local_f1() for c in self.selected_clients]
        z_norms = [
            float(np.linalg.norm(s['z_k'])) if s and s['z_k'] is not None else np.nan
            for s in self.uploaded_stats
        ]
        dz_norms = T

        is_unreliable = [int(c.is_malicious) for c in self.selected_clients]
        self._log_client_row(rnd, T, G, A, C, d_combined, beta,
                             z_norms, dz_norms, local_f1s, is_unreliable)

        if self.variant == 'fedgh':
            self._train_gh_header()
        elif self.variant == 'trimmedmean':
            self._aggregate_trimmed_mean()
        elif self.variant == 'fltrust':
            self._aggregate_fltrust()
        elif self.variant == 'median':
            self._aggregate_median()
        elif self.variant == 'flame':
            self._aggregate_flame()
        else:
            for p in self.global_model.encoder.parameters():
                p.data.zero_()
            for p in self.global_model.decoder.parameters():
                p.data.zero_()
            for w, cm in zip(beta, self.uploaded_models):
                for gp, cp in zip(self.global_model.encoder.parameters(),
                                   cm.encoder.parameters()):
                    gp.data.add_(cp.data * float(w))
                for gp, cp in zip(self.global_model.decoder.parameters(),
                                   cm.decoder.parameters()):
                    gp.data.add_(cp.data * float(w))
            if self.variant in ('abl_sup_standard', 'ditto'):
                for p in self.global_model.predictor.parameters():
                    p.data.zero_()
                for w, cm in zip(beta, self.uploaded_models):
                    for gp, cp in zip(self.global_model.predictor.parameters(),
                                       cm.predictor.parameters()):
                        gp.data.add_(cp.data * float(w))

        f1_mean = float(np.mean(local_f1s)) if local_f1s else np.nan
        snap = (rnd % self.snapshot_every == 0)
        if snap:
            path = f"{self._snapshot_dir}/representer_round{rnd:04d}.pt"
            torch.save({
                'encoder': self.global_model.encoder.state_dict(),
                'decoder': self.global_model.decoder.state_dict(),
                'round': rnd,
            }, path)
        with open(self._global_log_path, 'a', newline='') as f:
            csv.writer(f).writerow([rnd, _fmt(f1_mean), int(snap)])


    def _flatten_repr(self, model):
        return torch.cat([p.data.view(-1) for p in
                           list(model.encoder.parameters()) + list(model.decoder.parameters())])

    def _krum_beta(self, n):
        f = min(self.krum_f, max(0, (n - 3) // 2))
        num_neighbors = max(1, n - f - 2)

        vectors = [self._flatten_repr(m) for m in self.uploaded_models]
        dists = torch.zeros(n, n)
        for i in range(n):
            for j in range(i + 1, n):
                d = torch.sum((vectors[i] - vectors[j]) ** 2)
                dists[i, j] = d
                dists[j, i] = d

        scores = torch.zeros(n)
        for i in range(n):
            nearest = torch.topk(dists[i], k=min(num_neighbors, n - 1), largest=False).values
            scores[i] = nearest.sum()

        winner = int(torch.argmin(scores).item())
        beta = np.zeros(n)
        beta[winner] = 1.0
        return beta

    def _aggregate_trimmed_mean(self):
        n = len(self.uploaded_models)
        k = int(self.trim_beta * n)
        k = min(k, (n - 1) // 2)

        for attr in ('encoder', 'decoder'):
            global_params = list(getattr(self.global_model, attr).parameters())
            client_params = [list(getattr(m, attr).parameters()) for m in self.uploaded_models]
            for p_idx, server_param in enumerate(global_params):
                stacked = torch.stack([client_params[c][p_idx].data for c in range(n)], dim=0)
                sorted_vals, _ = torch.sort(stacked, dim=0)
                trimmed = sorted_vals[k: n - k] if k > 0 else sorted_vals
                server_param.data = trimmed.mean(dim=0)

    def _aggregate_median(self):
        for attr in ('encoder', 'decoder'):
            global_params = list(getattr(self.global_model, attr).parameters())
            client_params = [list(getattr(m, attr).parameters()) for m in self.uploaded_models]
            for p_idx, server_param in enumerate(global_params):
                stacked = torch.stack([cp[p_idx].data for cp in client_params], dim=0)
                server_param.data = stacked.quantile(0.5, dim=0)

    def _set_repr(self, vec):
        i = 0
        for p in list(self.global_model.encoder.parameters()) + list(self.global_model.decoder.parameters()):
            p.data = vec[i:i + p.numel()].view_as(p).clone()
            i += p.numel()

    def _aggregate_flame(self):
        from sklearn.cluster import HDBSCAN
        n = len(self.uploaded_models)
        g = self._flatten_repr(self.global_model)
        W = torch.stack([self._flatten_repr(m) for m in self.uploaded_models]).double()
        Wn = W / W.norm(dim=1, keepdim=True).clamp_min(1e-12)
        D = (1.0 - Wn @ Wn.T).clamp_min(0.0).numpy()
        np.fill_diagonal(D, 0.0)
        labels = HDBSCAN(min_cluster_size=n // 2 + 1, min_samples=1, metric='precomputed',
                         allow_single_cluster=True).fit_predict(D)
        if (labels >= 0).any():
            admitted = np.where(labels == np.bincount(labels[labels >= 0]).argmax())[0]
        else:
            admitted = np.arange(n)
        e = (W - g.double()).norm(dim=1)
        S = float(e.median())
        clipped = [g.double() + (W[i] - g.double()) * min(1.0, S / max(float(e[i]), 1e-12))
                   for i in admitted]
        agg = torch.stack(clipped).mean(dim=0)
        agg = agg + torch.randn_like(agg) * (self.flame_lambda * S)
        self._set_repr(agg.float())
        self.flame_admitted = [int(self.uploaded_ids[i]) for i in admitted]

    def _foolsgold_beta(self, n):
        g = self._flatten_repr(self.global_model)
        for cid, m in zip(self.uploaded_ids, self.uploaded_models):
            d = (self._flatten_repr(m) - g).double()
            self._fg_history[cid] = self._fg_history.get(cid, 0) + d
        H = torch.stack([self._fg_history[cid] for cid in self.uploaded_ids])
        Hn = H / H.norm(dim=1, keepdim=True).clamp_min(1e-12)
        cs = (Hn @ Hn.T).numpy() - np.eye(n)
        maxcs = cs.max(axis=1)
        for i in range(n):
            for j in range(n):
                if i != j and maxcs[i] < maxcs[j]:
                    cs[i, j] = cs[i, j] * maxcs[i] / maxcs[j]
        wv = np.clip(1.0 - cs.max(axis=1), 0.0, 1.0)
        if wv.max() > 0:
            wv = wv / wv.max()
        wv[wv == 1] = 0.99
        with np.errstate(divide='ignore'):
            wv = np.log(wv / (1 - wv)) + 0.5
        wv[np.isinf(wv) & (wv > 0)] = 1.0
        wv = np.clip(np.nan_to_num(wv, neginf=0.0), 0.0, 1.0)
        return wv / wv.sum() if wv.sum() > 0 else np.ones(n) / n

    def _build_trusted_root_data_exp(self):
        if self.trusted_source == 'train_frac':
            self._trusted_X = self._get_trusted_pool()[0]
            print(f"[FLTrust] trusted root dataset: {self._trusted_X.shape[0]} samples "
                  f"({self.trusted_frac:.0%} of each client's clean training set).")
            return
        X_trust = []
        for client in self.clients:
            n_taken = 0
            for x, _ in client.test_loader:
                take = min(self.fltrust_n_trust_per_client - n_taken, x.size(0))
                if take <= 0:
                    break
                X_trust.append(x[:take])
                n_taken += take
                if n_taken >= self.fltrust_n_trust_per_client:
                    break
        self._trusted_X = torch.cat(X_trust, dim=0)
        print(f"[FLTrust] built trusted root dataset: {self._trusted_X.shape[0]} "
              f"samples from {len(self.clients)} clients' clean test sets.")

    def _aggregate_fltrust(self):
        if self._trusted_X is None:
            self._build_trusted_root_data_exp()

        ref_model = copy.deepcopy(self.global_model)
        for p in ref_model.predictor.parameters():
            p.requires_grad = False
        for p in ref_model.encoder.parameters():
            p.requires_grad = True
        for p in ref_model.decoder.parameters():
            p.requires_grad = True
        opt = (torch.optim.SGD if os.environ.get('BASELINE_OPTIMIZER', 'adam') == 'sgd' else torch.optim.Adam)(
            list(ref_model.encoder.parameters()) + list(ref_model.decoder.parameters()),
            lr=self.clients[0].learning_rate)
        re_loss_fn = torch.nn.MSELoss()

        X = self._trusted_X.to(self.device)
        local_steps = self.clients[0].local_steps
        ref_model.train()
        for _ in range(local_steps):
            perm = torch.randperm(X.size(0))
            for i in range(0, X.size(0), self.batch_size):
                xb = X[perm[i:i + self.batch_size]]
                _, x_rec = ref_model(xb)
                loss = re_loss_fn(x_rec, xb)
                opt.zero_grad()
                loss.backward()
                opt.step()

        g0 = self._flatten_repr(ref_model) - self._flatten_repr(self.global_model)
        g0_norm = torch.norm(g0)

        n = len(self.uploaded_models)
        base = self._flatten_repr(self.global_model)
        updates = [self._flatten_repr(m) - base for m in self.uploaded_models]

        trust_scores = torch.zeros(n)
        for i, gi in enumerate(updates):
            gi_norm = torch.norm(gi)
            if gi_norm < 1e-12 or g0_norm < 1e-12:
                continue
            cos_sim = torch.dot(gi, g0) / (gi_norm * g0_norm)
            trust_scores[i] = max(0.0, cos_sim.item())

        total_trust = trust_scores.sum().item()
        if total_trust < 1e-12:
            return

        combined = torch.zeros_like(g0)
        for i, gi in enumerate(updates):
            if trust_scores[i] <= 0:
                continue
            gi_norm = torch.norm(gi)
            if gi_norm < 1e-12:
                continue
            combined += trust_scores[i] * (g0_norm / gi_norm) * gi
        combined /= total_trust

        offset = 0
        for p in list(self.global_model.encoder.parameters()) + \
                 list(self.global_model.decoder.parameters()):
            numel = p.data.numel()
            p.data.add_(combined[offset: offset + numel].view_as(p.data))
            offset += numel

    def _build_stimulus_data_exp(self):
        if self.trusted_source == 'train_frac':
            self._stimulus_X = self._get_trusted_pool()[2]
            print(f"[DPR-PPFL/FLARE] stimulus set: {self._stimulus_X.shape[0]} samples of the "
                  f"trusted pool ({self.trusted_frac:.0%} of each client's clean training set).")
            return
        X_stim = []
        for client in self.clients:
            n_taken = 0
            for x, _ in client.test_loader:
                take = min(self.dprppfl_n_stimulus_per_client - n_taken, x.size(0))
                if take <= 0:
                    break
                X_stim.append(x[:take])
                n_taken += take
                if n_taken >= self.dprppfl_n_stimulus_per_client:
                    break
        self._stimulus_X = torch.cat(X_stim, dim=0)
        print(f"[DPR-PPFL] built stimulus set: {self._stimulus_X.shape[0]} samples "
              f"from {len(self.clients)} clients' clean test sets.")

    @staticmethod
    def _rdm(model, X, device):
        model.eval()
        with torch.no_grad():
            Z = model.encoder(X.to(device))
        Zn = torch.nn.functional.normalize(Z, dim=1)
        return (Zn @ Zn.T)

    def _dprppfl_beta(self, n):
        if self._stimulus_X is None:
            self._build_stimulus_data_exp()

        rdm_glo = self._rdm(self.global_model, self._stimulus_X, self.device).flatten()
        rc = torch.zeros(n)
        for i, m in enumerate(self.uploaded_models):
            rdm_k = self._rdm(m, self._stimulus_X, self.device).flatten()
            x = rdm_k - rdm_k.mean()
            y = rdm_glo - rdm_glo.mean()
            denom = torch.norm(x) * torch.norm(y)
            corr = (x @ y) / denom if denom > 1e-12 else torch.tensor(0.0)
            rc[i] = corr ** 2

        rc_np = rc.numpy()
        rc_range = rc_np.max() - rc_np.min()
        rc_norm = (rc_np - rc_np.min()) / rc_range if rc_range > 1e-12 else np.zeros(n)

        if n < 2:
            kept = list(range(n))
        else:
            from sklearn.cluster import KMeans
            labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(
                rc_norm.reshape(-1, 1))
            size0, size1 = np.sum(labels == 0), np.sum(labels == 1)
            if size0 != size1:
                benign_label = 0 if size0 > size1 else 1
            else:
                benign_label = 0 if rc_norm[labels == 0].mean() >= rc_norm[labels == 1].mean() else 1
            kept = [i for i in range(n) if labels[i] == benign_label]
        if not kept:
            kept = list(range(n))

        beta = np.zeros(n)
        for i in kept:
            beta[i] = 1.0 / len(kept)
        return beta

    def _get_trusted_pool(self):
        if self._trusted_pool is not None:
            return self._trusted_pool
        rng = np.random.default_rng(10_000 + int(self.seed))
        Xs, ys = [], []
        for client in sorted(self.clients, key=lambda c: c.id):
            if hasattr(client, '_base_X'):
                Xc, yc = np.asarray(client._base_X), np.asarray(client._base_Y)
            else:
                xb, yb = zip(*[(x.view(x.size(0), -1), y) for x, y in client.load_train_data()])
                Xc, yc = torch.cat(xb).numpy(), torch.cat(yb).numpy()
            k = max(1, int(round(self.trusted_frac * len(yc))))
            idx = rng.choice(len(yc), size=min(k, len(yc)), replace=False)
            Xs.append(Xc[idx]); ys.append(yc[idx])
        X = torch.tensor(np.concatenate(Xs), dtype=torch.float32)
        y = torch.tensor(np.concatenate(ys), dtype=torch.int64)
        m = min(self.trusted_max_stimulus, len(y))
        sub = torch.tensor(rng.choice(len(y), size=m, replace=False))
        self._trusted_pool = (X, y, X[sub])
        print(f"[trusted] pool of {len(y)} samples from {len(self.clients)} clients' clean "
              f"training sets ({self.trusted_frac:.0%} each); stimulus subset {m}.")
        return self._trusted_pool

    def _flare_init_global(self):
        self._flare_initialized = True
        if self.trusted_source == 'train_frac':
            X = self._get_trusted_pool()[0]
        else:
            if self._stimulus_X is None:
                self._build_stimulus_data_exp()
            X = self._stimulus_X
        model = self.global_model
        params = list(model.encoder.parameters()) + list(model.decoder.parameters())
        opt = (torch.optim.SGD if os.environ.get('BASELINE_OPTIMIZER', 'adam') == 'sgd'
               else torch.optim.Adam)(params, lr=self.clients[0].learning_rate)
        loss_fn = torch.nn.MSELoss()
        X = X.to(self.device)
        model.train()
        for _ in range(self.clients[0].local_steps):
            perm = torch.randperm(X.size(0))
            for i in range(0, X.size(0), self.batch_size):
                xb = X[perm[i:i + self.batch_size]]
                opt.zero_grad()
                loss = loss_fn(model.decoder(model.encoder(xb)), xb)
                loss.backward()
                opt.step()
        print(f"[FLARE] initialized the global encoder+decoder on {X.size(0)} auxiliary samples.")

    @staticmethod
    def _mmd2_unbiased(Kxx, Kyy, Kxy):
        m, n = Kxx.size(0), Kyy.size(0)
        sxx = (Kxx.sum() - Kxx.diagonal().sum()) / (m * (m - 1))
        syy = (Kyy.sum() - Kyy.diagonal().sum()) / (n * (n - 1))
        return float(sxx + syy - 2.0 * Kxy.mean())

    def _flare_beta(self, n):
        if self._stimulus_X is None:
            self._build_stimulus_data_exp()
        X = self._stimulus_X.to(self.device)
        R = []
        with torch.no_grad():
            for m in self.uploaded_models:
                m.eval()
                R.append(m.encoder(X).double())
        if n < 2:
            return np.ones(n) / max(n, 1)
        P = torch.cat(R)
        g = torch.Generator().manual_seed(0)
        sub = P[torch.randperm(P.size(0), generator=g)[:2000]]
        d2 = torch.cdist(sub, sub).pow(2)
        med = d2[d2 > 0].median() if (d2 > 0).any() else torch.tensor(1.0, dtype=d2.dtype)
        gamma = 1.0 / float(med)
        K = lambda A, B: torch.exp(-gamma * torch.cdist(A, B).pow(2))
        Kself = [K(r, r) for r in R]
        mmd = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                mmd[i, j] = mmd[j, i] = self._mmd2_unbiased(Kself[i], Kself[j], K(R[i], R[j]))
        k = int(round(n * self.flare_nn_frac))
        counts = np.zeros(n)
        for i in range(n):
            order = [j for j in np.argsort(mmd[i], kind='stable') if j != i][:k]
            counts[order] += 1
        z = counts / self.flare_tau
        z = np.exp(z - z.max())
        return z / z.sum()

    def _build_trusted_reference_exp(self):
        from sklearn.svm import SVC
        if self.trusted_source == 'train_frac':
            X_pool, y_pool, _ = self._get_trusted_pool()
            svm = SVC(kernel='rbf')
            svm.fit(X_pool.numpy(), y_pool.numpy())
            self._trusted_svm = svm
            print(f"[LFGuard] trained trusted reference SVM on {len(y_pool)} samples "
                  f"({self.trusted_frac:.0%} of each client's clean training set).")
            return
        X_trust, y_trust = [], []
        for client in self.clients:
            n_taken = 0
            for x, y in client.test_loader:
                x = x.view(x.size(0), -1).cpu().numpy()
                y = y.cpu().numpy()
                take = min(self.lfguard_n_trust_per_client - n_taken, x.shape[0])
                if take <= 0:
                    break
                X_trust.append(x[:take])
                y_trust.append(y[:take])
                n_taken += take
                if n_taken >= self.lfguard_n_trust_per_client:
                    break
        X_trust = np.concatenate(X_trust, axis=0)
        y_trust = np.concatenate(y_trust, axis=0)
        svm = SVC(kernel='rbf')
        svm.fit(X_trust, y_trust)
        self._trusted_svm = svm
        print(f"[LFGuard] trained trusted reference SVM on {len(y_trust)} samples "
              f"from {len(self.clients)} clients' clean test sets.")

    def _lfguard_beta(self, n):
        if self._trusted_svm is None:
            self._build_trusted_reference_exp()

        num_remove = min(self.lfguard_num_remove, max(0, n - 1))
        scores = []
        for client in self.selected_clients:
            X_local, y_local = [], []
            for x, y in client.train_loader:
                X_local.append(x.view(x.size(0), -1).cpu().numpy())
                y_local.append(y.cpu().numpy())
            X_local = np.concatenate(X_local, axis=0)
            y_local = np.concatenate(y_local, axis=0)
            y_pred = self._trusted_svm.predict(X_local)
            scores.append(int(np.sum(y_pred != y_local)))

        suspects = set(np.argsort(scores)[n - num_remove:]) if num_remove > 0 else set()
        kept = [i for i in range(n) if i not in suspects]
        if not kept:
            kept = list(range(n))
        beta = np.zeros(n)
        for i in kept:
            beta[i] = 1.0 / len(kept)
        return beta

    def _log_client_row(self, rnd, T, G, A, C, d, beta,
                         z_norms, dz_norms, local_f1s, is_unreliable):
        with open(self._client_log_path, 'a', newline='') as f:
            w = csv.writer(f)
            for i, cid in enumerate(self.uploaded_ids):
                w.writerow([
                    self.seed, self.dataset, self.attack_type,
                    self.alpha, self.malicious_ratio,
                    self.flip_rate, self.nu, self.delta, self.t_onset,
                    self.variant, rnd, cid, is_unreliable[i],
                    _fmt(z_norms[i]), _fmt(dz_norms[i]),
                    _fmt(beta[i]), _fmt(local_f1s[i]),
                ])


    def test_metrics(self):
        total_acc, total_f1, total_recall, total_prec = [], [], [], []
        num_samples = 0
        for c in self.selected_clients:
            if hasattr(c, 'test_metrics'):
                acc, prec, rec, f1, ns = c.test_metrics()
            else:
                continue
            if os.environ.get('FEDEXP_DUMP_Z') or os.environ.get('FEDEXP_CLIENT_F1'):
                with open(f"{self.result_path}/client_test_f1.csv", 'a') as fh:
                    fh.write(f"{len(self.rs_test_f1)},{c.id},{int(getattr(c, 'is_malicious', False))},{f1:.6f},{ns}\n")
            total_acc.append(acc * ns)
            total_f1.append(f1 * ns)
            total_recall.append(rec * ns)
            total_prec.append(prec * ns)
            num_samples += ns
        return total_acc, total_f1, total_recall, total_prec, num_samples

    def train_metrics(self):
        num_samples, losses = [], []
        for c in self.selected_clients:
            ll = c.train_metrics()
            if not ll:
                continue
            self.train_losses[c.id].append(float(np.mean(ll)))
            num_samples.append(len(ll))
            losses.extend(ll)
        return num_samples, losses

    def evaluate(self):
        stats_train = self.train_metrics()
        train_loss = (sum(stats_train[1]) / sum(stats_train[0])
                      if stats_train[0] else float('nan'))
        self.rs_train_loss.append(train_loss)

        stats_test = self.test_metrics()
        total_n = stats_test[4]
        if total_n == 0:
            return
        test_acc = sum(stats_test[0]) / total_n
        test_f1  = sum(stats_test[1]) / total_n
        test_rec = sum(stats_test[2]) / total_n
        test_prc = sum(stats_test[3]) / total_n

        self.rs_test_acc.append(test_acc)
        self.rs_test_f1.append(test_f1)
        self.rs_test_recall.append(test_rec)
        self.rs_test_precision.append(test_prc)

        msg = (f"  [eval] loss={train_loss:.4f}  "
               f"acc={test_acc:.4f}  f1={test_f1:.4f}  "
               f"rec={test_rec:.4f}  prec={test_prc:.4f}")
        print(msg)
        with open(self.log_file, 'a') as f:
            f.write(msg + '\n')

    def save_results(self):
        payload = {
            'acc': self.rs_test_acc,
            'f1': self.rs_test_f1,
            'recall': self.rs_test_recall,
            'precision': self.rs_test_precision,
            'loss': self.train_losses,
            'variant': self.variant,
            'attack_type': self.attack_type,
            'seed': self.seed,
        }
        with open(f'{self.result_path}/metrics_results.pkl', 'wb') as f:
            pickle.dump(payload, f)
