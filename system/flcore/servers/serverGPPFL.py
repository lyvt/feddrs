import copy
import os
import pickle
import time
import numpy as np
import torch

from flcore.clients.clientGPPFL import ClientGPPFL
from utils.data_utils import read_client_data


class GPPFL(object):
    def __init__(self, args, times):
        self.device = args.device
        self.poison_attack = args.poison_attack
        self.dataset = args.dataset
        self.global_rounds = args.global_rounds
        self.global_model = copy.deepcopy(args.model)

        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = args.random_join_ratio
        self.join_clients = max(1, int(self.num_clients * self.join_ratio))

        self.clients = []
        self.selected_clients = []

        self.data_type = args.data_type
        self.algo = args.algorithm
        self.times = times
        self.pat = args.patition
        self.alpha = args.alpha_dir

        self.gamma_user = getattr(args, 'gppfl_gamma', -1.0)
        self.use_history = getattr(args, 'gppfl_use_history', True)

        self.rs_train_loss = []
        self.rs_test_acc = []
        self.rs_test_f1 = []
        self.rs_test_precision = []
        self.rs_test_recall = []

        self.history = {}
        self.observed_clients = set()

        self.synced_clients = set()

        self.set_clients(args, ClientGPPFL)
        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("\nAlgorithm:", self.algo, "Dataset:", self.dataset)
        print("Finished creating server and clients.")

        self.result_path = os.path.join(
            '..',
            'results-' + self.pat + '-' + str(self.alpha) + '-attack-' + str(self.poison_attack),
            self.dataset, self.data_type, self.algo, time.strftime("%Y%m%d-%H%M%S") + f'-{os.getpid()}'
        )
        os.makedirs(self.result_path, exist_ok=False)
        self.log_file = f"{self.result_path}/tracking.log"
        with open(self.log_file, 'a') as f:
            f.write(f"\nAlgorithm: {self.algo}\nDataset: {self.dataset}\n")

        self.budget = []
        self.train_losses = {i: [] for i in range(self.num_clients)}
        self.model_list = {}

    def set_clients(self, args, clientObj):
        for i in range(self.num_clients):
            train_data = read_client_data(self.dataset, i, partition=self.pat,
                                          alpha=self.alpha, data_type='train',
                                          poison_attack=self.poison_attack)
            test_data = read_client_data(self.dataset, i, partition=self.pat,
                                         alpha=self.alpha, data_type='test',
                                         poison_attack=self.poison_attack)
            client = clientObj(args=args, id=i,
                               train_samples=len(train_data),
                               test_samples=len(test_data))
            self.clients.append(client)

    def select_clients(self):
        if self.random_join_ratio:
            join_clients = np.random.choice(
                range(self.join_clients, self.num_clients + 1), 1, replace=False)[0]
        else:
            join_clients = self.join_clients
        return list(np.random.choice(self.clients, join_clients, replace=False))

    def train(self):
        for epoch in range(self.global_rounds + 1):
            s_t = time.time()

            self.selected_clients = self.select_clients()

            self.send_models()

            print(f"\n-------------Round number: {epoch}-------------")
            with open(self.log_file, 'a') as f:
                f.write(f"-------------Round number: {epoch}-------------\n")
            print("\nEvaluate global / personalized models")
            self.evaluate()

            for client in self.selected_clients:
                client.train()

            models_snapshot = [copy.deepcopy(self.global_model)]
            for c in self.clients:
                models_snapshot.append(copy.deepcopy(c.model))
            self.model_list[epoch] = models_snapshot

            d_flat, gradients_online, online_ids = self.compute_global_direction()

            gammas = self.compute_personalization_scalars(d_flat,
                                                          gradients_online,
                                                          online_ids)

            for client, gamma in zip(self.selected_clients, gammas):
                gamma_to_use = self.gamma_user if self.gamma_user >= 0 else gamma
                client.build_personalized_model(d_flat, gamma_to_use)
                client.update_global_model(d_flat)

            self.apply_global_update(d_flat)

            self._update_history(gradients_online, online_ids, epoch)

            self.budget.append(time.time() - s_t)
            print('Time:', self.budget[-1])

        print("\nAlgorithm:", self.algo, "Dataset:", self.dataset)
        print("\nBest performance metrics")
        print("\tacc:", max(self.rs_test_acc) if self.rs_test_acc else 0.0)
        if self.rs_test_f1:
            print("\tf1:", max(self.rs_test_f1))
            print("\trecall:", max(self.rs_test_recall))
            print("\tprecision:", max(self.rs_test_precision))
        if len(self.budget) > 1:
            print("\tTime:", sum(self.budget[1:]) / len(self.budget[1:]))

        self.save_results()

    def send_models(self):
        assert len(self.clients) > 0
        for client in self.selected_clients:
            if client.id not in self.synced_clients:
                client.set_parameters(self.global_model)
                self.synced_clients.add(client.id)

    def compute_global_direction(self):
        gradients_online, losses_online, online_ids = [], [], []
        for c in self.selected_clients:
            if c.local_gradient is None:
                continue
            gradients_online.append(c.local_gradient.float())
            losses_online.append(c.global_loss)
            online_ids.append(c.id)
            self.observed_clients.add(c.id)

        if len(gradients_online) == 0:
            d_flat = torch.zeros_like(
                torch.cat([p.data.view(-1) for p in self.global_model.parameters()])
            ).cpu()
            return d_flat, gradients_online, online_ids

        norms = torch.tensor([g.norm().item() for g in gradients_online])
        mean_norm = float(norms.mean().item())
        eps = 1e-12
        gradients_online = [
            g / (g.norm() + eps) * mean_norm for g in gradients_online
        ]

        L = torch.tensor(losses_online, dtype=torch.float32)
        ones = torch.ones_like(L)
        L_norm = float(L.norm().item())
        ones_norm = float(ones.norm().item())
        if L_norm < eps:
            q = torch.zeros_like(L)
        else:
            q = (1.0 / L_norm) * (
                (torch.dot(L, ones) * L) / (ones_norm * (L_norm ** 2))
                - ones / ones_norm
            )
        g_F = torch.zeros_like(gradients_online[0])
        for qi, gi in zip(q.tolist(), gradients_online):
            g_F = g_F + qi * gi

        history_grads, history_ids = [], []
        if self.use_history and len(self.observed_clients) > 0:
            M = len(self.observed_clients)
            St = max(1, len(online_ids))
            tau = max(1, M // St)
            current_round = len(self.budget)
            for cid, (g_hist, last_seen) in self.history.items():
                if cid in online_ids:
                    continue
                if (current_round - last_seen) <= tau:
                    history_grads.append(g_hist.float())
                    history_ids.append(cid)

        all_grads = list(gradients_online) + [g_F] + list(history_grads)
        G = torch.stack(all_grads, dim=1)

        weights = self._solve_qp(G)

        d_flat = -(G @ torch.tensor(weights, dtype=torch.float32))

        d_bar = -torch.stack(gradients_online, dim=0).mean(dim=0)
        d_norm = float(d_flat.norm().item())
        if d_norm > eps:
            d_flat = d_flat * (float(d_bar.norm().item()) / d_norm)

        return d_flat, gradients_online, online_ids

    def compute_personalization_scalars(self, d_flat, gradients_online, online_ids):
        if len(gradients_online) == 0:
            return []

        gammas = []
        for i, g_i in enumerate(gradients_online):
            v = (-g_i - d_flat)
            gamma = 1.0
            for j, g_j in enumerate(gradients_online):
                if j == i:
                    continue
                a = float(torch.dot(v, g_j).item())
                b = float(torch.dot(d_flat, g_j).item())
                if a > 1e-12:
                    upper = -b / a
                    if upper < gamma:
                        gamma = upper
            gamma = max(0.0, min(1.0, gamma))
            gammas.append(gamma)
        return gammas

    def apply_global_update(self, d_flat):
        eta = self.selected_clients[0].learning_rate if self.selected_clients else 0.0
        idx = 0
        d_flat = d_flat.to(next(self.global_model.parameters()).device)
        for p in self.global_model.parameters():
            n = p.data.numel()
            p.data = p.data + eta * d_flat[idx:idx + n].view_as(p.data)
            idx += n

    def _update_history(self, gradients_online, online_ids, current_round):
        for cid, g in zip(online_ids, gradients_online):
            self.history[cid] = (g.detach().cpu(), current_round)

    @staticmethod
    def _solve_qp(G, max_iter=200, tol=1e-7):
        M = (G.t() @ G).cpu().numpy().astype(np.float64)
        k = M.shape[0]
        xi = np.full(k, 1.0 / k, dtype=np.float64)

        for _ in range(max_iter):
            grad = M @ xi
            j = int(np.argmin(grad))

            v = np.zeros(k); v[j] = 1.0
            diff = v - xi
            denom = float(diff @ (M @ diff))
            if denom < tol:
                break
            num = -float(diff @ (M @ xi))
            gamma = num / denom
            gamma = max(0.0, min(1.0, gamma))
            xi_new = xi + gamma * diff

            if np.linalg.norm(xi_new - xi) < tol:
                xi = xi_new
                break
            xi = xi_new

        xi = np.clip(xi, 0.0, None)
        s = xi.sum()
        if s > 0:
            xi = xi / s
        else:
            xi = np.full(k, 1.0 / k)
        return xi

    def test_metrics(self):
        total_acc, total_precision, total_recall, total_f1 = [], [], [], []
        num_samples = 0

        print('Performance Metrics')
        with open(self.log_file, 'a') as f:
            f.write('Performance Metrics\n')

        for c in self.selected_clients:
            acc, precision, recall, f1, ns = c.test_metrics()
            print(f'\tClient {c.id}: acc {round(acc, 2)}, precision: {round(precision, 2)}, '
                  f'recall: {round(recall, 2)}, f1: {round(f1, 2)}')
            with open(self.log_file, 'a') as f:
                f.write(f'\tClient {c.id}: acc {round(acc, 2)}, precision: {round(precision, 2)}, '
                        f'recall: {round(recall, 2)}, f1: {round(f1, 2)}\n')

            ns = 1
            total_acc.append(acc * ns)
            total_recall.append(recall * ns)
            total_f1.append(f1 * ns)
            total_precision.append(precision * ns)
            num_samples += ns

        return total_acc, total_f1, total_recall, total_precision, num_samples

    def train_metrics(self):
        num_samples, losses = [], []
        print("Train Loss")
        with open(self.log_file, 'a') as f:
            f.write('Train Loss\n')
        for c in self.selected_clients:
            list_loss = c.train_metrics()
            loss = sum(list_loss) / max(1, len(list_loss))
            self.train_losses[c.id].append(loss)
            print(f'\tClient {c.id}: Train loss: {round(loss, 2)}')
            with open(self.log_file, 'a') as f:
                f.write(f'\tClient {c.id}: Train loss: {round(loss, 2)}\n')
            num_samples.append(len(list_loss))
            losses.extend(list_loss)
        return num_samples, losses

    def evaluate(self):
        stats_train = self.train_metrics()
        if sum(stats_train[0]) > 0:
            train_loss = sum(stats_train[1]) * 1.0 / sum(stats_train[0])
        else:
            train_loss = 0.0
        self.rs_train_loss.append(train_loss)

        stats_test = self.test_metrics()
        denom = max(1, stats_test[4])
        test_acc = sum(stats_test[0]) / denom
        test_f1 = sum(stats_test[1]) / denom
        test_recall = sum(stats_test[2]) / denom
        test_precision = sum(stats_test[3]) / denom

        self.rs_test_acc.append(test_acc)
        self.rs_test_f1.append(test_f1)
        self.rs_test_precision.append(test_precision)
        self.rs_test_recall.append(test_recall)

        print("\nAlgorithm:", self.algo, "Dataset:", self.dataset)
        print("Overall Performance Metrics")
        print("\ttrain loss avg: {:.4f}".format(train_loss))
        print("\ttest acc avg: {:.4f}".format(test_acc))
        print("\ttest f1 avg: {:.4f}".format(test_f1))
        print("\ttest recall avg: {:.4f}".format(test_recall))
        print("\ttest precision avg: {:.4f}".format(test_precision))

        with open(self.log_file, 'a') as f:
            f.write("\nAlgorithm: {}, Dataset: {}\n".format(self.algo, self.dataset))
            f.write("Overall Performance Metrics\n")
            f.write("\ttrain loss avg: {:.4f}\n".format(train_loss))
            f.write("\ttest acc avg: {:.4f}\n".format(test_acc))
            f.write("\ttest f1 avg: {:.4f}\n".format(test_f1))
            f.write("\ttest recall avg: {:.4f}\n".format(test_recall))
            f.write("\ttest precision avg: {:.4f}\n".format(test_precision))

    def save_results(self):
        metrics_results = {
            'acc': self.rs_test_acc,
            'f1': self.rs_test_f1,
            'recall': self.rs_test_recall,
            'precision': self.rs_test_precision,
            'loss': self.train_losses,
        }
        with open(f'{self.result_path}/metrics_results.pkl', 'wb') as f:
            pickle.dump(metrics_results, f)
        with open(f'{self.result_path}/models.pkl', 'wb') as f:
            pickle.dump(self.model_list, f)
