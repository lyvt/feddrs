import copy
import os
import torch
import torch.nn as nn
import numpy as np
from utils.data_utils import read_client_data
from torch.utils.data import DataLoader
from sklearn import metrics as sk_metrics


class ClientDRS(object):

    def __init__(self, args, id, train_samples, test_samples):
        self.model = copy.deepcopy(args.model)
        self.pat = args.patition
        self.alpha = args.alpha_dir
        self.poison_attack = args.poison_attack
        self.dataset = args.dataset
        self.device = args.device
        self.id = id
        self.data_type = args.data_type

        self.train_samples = train_samples
        self.test_samples = test_samples
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.local_steps = args.local_steps
        self.num_classes = args.num_classes

        self.freeze_encoder_for_predictor = getattr(args, 'freeze_encoder_for_predictor', True)
        self.min_class_count = getattr(args, 'min_class_count', 10)
        self.distance = getattr(args, 'distance', 'euclidean')

        self.is_unreliable = (str(self.poison_attack) != '0')

        self.re_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()

        opt = torch.optim.SGD if os.environ.get('FEDDRS_OPTIMIZER', 'adam') == 'sgd' else torch.optim.Adam
        self.opt_representer = opt(
            list(self.model.encoder.parameters()) +
            list(self.model.decoder.parameters()),
            lr=self.learning_rate,
        )
        self.opt_predictor = opt(
            self.model.predictor.parameters(),
            lr=self.learning_rate,
        )

        self.znorm = os.environ.get('FEDDRS_ZNORM', '0') == '1'
        self.pred_mult = int(os.environ.get('FEDDRS_PRED_MULT', '1'))
        self.recon_sum = os.environ.get('FEDDRS_RECON', 'mean') == 'sum'
        self.pred_cache = os.environ.get('FEDDRS_PRED_CACHE', '0') == '1'
        self._zmu, self._zsd = None, None

        self.train_loader = self._load_train_data()
        self.test_loader = self._load_test_data()

    def _pred_input(self, z):
        if self._zmu is None:
            return z
        return (z - self._zmu) / self._zsd

    def _update_zstats(self):
        with torch.no_grad():
            Z = torch.cat([self.model.encoder(x.to(self.device)) for x, _ in self.train_loader])
        self._zmu, self._zsd = Z.mean(0), Z.std(0, unbiased=False) + 1e-6


    def train(self):
        self.model.train()

        for p in self.model.predictor.parameters():
            p.requires_grad = False
        for p in self.model.encoder.parameters():
            p.requires_grad = True
        for p in self.model.decoder.parameters():
            p.requires_grad = True

        for _ in range(self.local_steps):
            for x, _ in self.train_loader:
                x = x.to(self.device)
                z = self.model.encoder(x)
                x_recon = self.model.decoder(z)
                loss = ((x_recon - x) ** 2).sum(1).mean() if self.recon_sum else self.re_loss(x_recon, x)
                self.opt_representer.zero_grad()
                loss.backward()
                self.opt_representer.step()

        for p in self.model.encoder.parameters():
            p.requires_grad = False
        for p in self.model.decoder.parameters():
            p.requires_grad = False
        for p in self.model.predictor.parameters():
            p.requires_grad = True

        if not self.freeze_encoder_for_predictor:
            for p in self.model.encoder.parameters():
                p.requires_grad = True

        if self.znorm:
            self._update_zstats()
        if self.pred_cache and self.freeze_encoder_for_predictor:
            with torch.no_grad():
                Z, Y = zip(*[(self._pred_input(self.model.encoder(x.to(self.device))), y)
                             for x, y in self.train_loader])
            Z, Y = torch.cat(Z), torch.cat(Y).to(self.device).long()
            bs = self.train_loader.batch_size
            for _ in range(self.local_steps * self.pred_mult):
                perm = torch.randperm(len(Z))
                for b in range(0, len(Z), bs):
                    i = perm[b:b + bs]
                    loss = self.ce_loss(self.model.predictor(Z[i]), Y[i])
                    self.opt_predictor.zero_grad()
                    loss.backward()
                    self.opt_predictor.step()
            for p in self.model.parameters():
                p.requires_grad = True
            return
        for _ in range(self.local_steps * self.pred_mult):
            for x, y in self.train_loader:
                x = x.to(self.device)
                y = y.to(self.device).long()

                if self.freeze_encoder_for_predictor:
                    with torch.no_grad():
                        z = self.model.encoder(x)
                    z = z.detach()
                    logits = self.model.predictor(self._pred_input(z))
                else:
                    z = self.model.encoder(x)
                    logits = self.model.predictor(self._pred_input(z))

                loss = self.ce_loss(logits, y)
                self.opt_predictor.zero_grad()
                loss.backward()
                self.opt_predictor.step()

        for p in self.model.parameters():
            p.requires_grad = True


    def compute_latent_statistics(self):
        self.model.eval()
        all_z, all_y = [], []

        with torch.no_grad():
            for x, y in self.train_loader:
                x = x.to(self.device)
                z = self.model.encoder(x)
                all_z.append(z.cpu().numpy())
                all_y.append(y.numpy())

        if not all_z:
            return None

        Z = np.concatenate(all_z, axis=0).astype(np.float64)
        Y = np.concatenate(all_y, axis=0)

        z_k = Z.mean(axis=0)

        class_centroids, class_counts, class_spreads = {}, {}, {}
        for c in np.unique(Y):
            mask = (Y == c)
            n_c = int(mask.sum())
            if n_c < self.min_class_count:
                continue
            Z_c = Z[mask]
            centroid = Z_c.mean(axis=0)
            spread = float(np.sqrt(np.mean(np.linalg.norm(Z_c - centroid, axis=1) ** 2)))
            class_centroids[int(c)] = centroid
            class_counts[int(c)] = n_c
            class_spreads[int(c)] = spread

        return {
            'z_k': z_k,
            'class_centroids': class_centroids,
            'class_counts': class_counts,
            'class_spreads': class_spreads,
            'n_k': len(Z),
        }


    def set_parameters(self, global_model):
        for gp, lp in zip(global_model.encoder.parameters(),
                           self.model.encoder.parameters()):
            lp.data = gp.data.clone()
        for gp, lp in zip(global_model.decoder.parameters(),
                           self.model.decoder.parameters()):
            lp.data = gp.data.clone()


    def test_metrics(self):
        self.model.eval()
        y_true, y_pred = [], []

        with torch.no_grad():
            for x, y in self.test_loader:
                x = x.to(self.device)
                z = self.model.encoder(x)
                logits = self.model.predictor(self._pred_input(z))
                y_pred.append(torch.argmax(logits, dim=1).cpu().numpy())
                y_true.append(y.numpy())

        y_pred = np.concatenate(y_pred)
        y_true = np.concatenate(y_true)

        acc = sk_metrics.accuracy_score(y_true, y_pred)
        precision = sk_metrics.precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = sk_metrics.recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1 = sk_metrics.f1_score(y_true, y_pred, average='macro', zero_division=0)
        return acc, precision, recall, f1, len(y_pred)

    def train_metrics(self):
        self.model.eval()
        losses = []

        with torch.no_grad():
            for x, _ in self.train_loader:
                x = x.to(self.device)
                z = self.model.encoder(x)
                x_recon = self.model.decoder(z)
                losses.append(self.re_loss(x_recon, x).item())

        return losses


    def _load_train_data(self):
        poison_str = str(self.poison_attack)
        data = read_client_data(self.dataset, self.id, partition=self.pat,
                                alpha=self.alpha, data_type='train',
                                type=self.data_type,
                                poison_attack=poison_str)
        bs = min(self.batch_size, max(len(data), 1))
        return DataLoader(data, bs, drop_last=False, shuffle=True)

    def _load_test_data(self):
        poison_str = str(self.poison_attack)
        data = read_client_data(self.dataset, self.id, partition=self.pat,
                                alpha=self.alpha, data_type='test',
                                type=self.data_type,
                                poison_attack=poison_str)
        return DataLoader(data, 1, drop_last=False, shuffle=False)
