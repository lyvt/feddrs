import copy
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn import metrics as sk_metrics

from utils.data_utils import read_client_data
from utils.column_schema import infer_column_schema, get_benign_label, get_valid_range
from utils.px_inject import PxInjector
from flcore.clients.clientRPZ import ClientRPZ
from flcore.clients.clientRPZ_NDA import ClientRPZ_NDA
from flcore.clients.clientDRS import ClientDRS


class AttackMixin:

    def init_attack(self, exp_params):
        self.attack_type  = exp_params.get('attack_type', 'none')
        self.is_malicious = exp_params.get('is_malicious', False)
        self.flip_rate    = exp_params.get('flip_rate', 0.3)
        self.nu           = exp_params.get('nu', 0.5)
        self.delta        = exp_params.get('delta', 2.0)
        self.t_onset      = exp_params.get('t_onset', 20)
        self.flip_onset   = exp_params.get('flip_onset', 0)
        self.px_mode      = exp_params.get('px_mode', 'pc1')
        self.seed         = exp_params.get('seed', 0)
        self.current_round = 0

        self._base_X, self._base_Y = self._load_base_arrays()

        C_cont = exp_params.get('C_cont', None)
        C_cat  = exp_params.get('C_cat',  None)
        if C_cont is None or C_cat is None:
            C_cont, C_cat = infer_column_schema(self._base_X)
        self._C_cont = C_cont
        self._C_cat  = C_cat

        benign_label  = exp_params.get('benign_label',
                                        get_benign_label(self.dataset))
        valid_range   = exp_params.get('valid_range',
                                        get_valid_range(self.dataset))

        self._train_Y_effective = self._base_Y.copy()
        if self.is_malicious and self.attack_type in ('label_flip', 'both'):
            rng = np.random.default_rng(self.seed + self.id)
            n = len(self._train_Y_effective)
            flip_idx = rng.choice(n, size=int(self.flip_rate * n), replace=False)
            for i in flip_idx:
                self._train_Y_effective[i] = (
                    0 if self._train_Y_effective[i] != 0 else 1
                )

        self._injector = None
        if self.is_malicious and self.attack_type in ('px_inject', 'both'):
            self._injector = PxInjector(
                nu=self.nu,
                delta=self.delta,
                C_cont=self._C_cont,
                benign_label=benign_label,
                valid_range=valid_range,
                seed=self.seed + self.id * 1000,
                mode=self.px_mode,
            )
            benign_mask = (self._base_Y == benign_label)
            self._benign_X = self._base_X[benign_mask]
            self._attack_X = self._base_X[~benign_mask]


    def _load_base_arrays(self):
        data = read_client_data(
            self.dataset, self.id,
            partition=self.pat, alpha=self.alpha,
            data_type='train', type=self.data_type, poison_attack='0',
        )
        X = torch.stack([item[0] for item in data]).numpy()
        Y = torch.stack([item[1] for item in data]).numpy()
        return X.astype(np.float64), Y.astype(np.int64)

    def _build_train_loader(self, round_num: int) -> DataLoader:
        X = self._base_X.copy()
        Y = (self._train_Y_effective if round_num >= self.flip_onset else self._base_Y).copy()

        if self.is_malicious and self._injector is not None:
            if round_num >= self.t_onset:
                if not self._injector.is_ready and not getattr(self, '_injector_disabled', False):
                    if len(self._benign_X) >= 2:
                        if not self._injector.setup(self._benign_X, self._attack_X):
                            self._injector_disabled = True
                    elif not getattr(self, '_injector_skip_warned', False):
                        print(f"[AttackMixin] client {self.id}: only "
                              f"{len(self._benign_X)} local benign row(s) at "
                              f"round {round_num}, skipping px_inject setup "
                              f"(will retry once >=2 benign rows are available "
                              f"— not expected to change across rounds since "
                              f"the local partition is fixed).")
                        self._injector_skip_warned = True
                if self._injector.is_ready:
                    X, Y = self._injector.inject(X, Y)

        X_t = torch.tensor(X, dtype=torch.float32)
        Y_t = torch.tensor(Y, dtype=torch.int64)
        dataset = TensorDataset(X_t, Y_t)
        bs = min(self.batch_size, max(len(dataset), 1))
        return DataLoader(dataset, bs, drop_last=False, shuffle=True)


    def train_with_round(self, round_num: int):
        self.current_round = round_num
        self.train_loader = self._build_train_loader(round_num)
        self.train()


    def get_local_f1(self) -> float:
        self.model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in self.train_loader:
                x = x.to(self.device)
                z = self.model.encoder(x)
                logits = self.model.predictor(z)
                y_pred.append(torch.argmax(logits, dim=1).cpu().numpy())
                y_true.append(y.numpy())
        y_pred = np.concatenate(y_pred)
        y_true = np.concatenate(y_true)
        return float(sk_metrics.f1_score(y_true, y_pred,
                                         average='macro', zero_division=0))


class ClientRPZ_Exp(AttackMixin, ClientRPZ):
    def __init__(self, args, id, train_samples, test_samples, exp_params=None):
        ClientRPZ.__init__(self, args, id, train_samples, test_samples)
        if exp_params:
            self.init_attack(exp_params)
        else:
            self._set_attack_none()

    def _set_attack_none(self):
        self.attack_type = 'none'
        self.is_malicious = False
        self.current_round = 0
        self._injector = None


class ClientRPZ_NDA_Exp(AttackMixin, ClientRPZ_NDA):
    def __init__(self, args, id, train_samples, test_samples, exp_params=None):
        ClientRPZ_NDA.__init__(self, args, id, train_samples, test_samples)
        if exp_params:
            self.init_attack(exp_params)
        else:
            self._set_attack_none()

    def _set_attack_none(self):
        self.attack_type = 'none'
        self.is_malicious = False
        self.current_round = 0
        self._injector = None


class ClientFedPer_Exp(ClientRPZ_NDA_Exp):
    def train(self):
        self.model.train()
        for p in self.model.decoder.parameters():
            p.requires_grad = False
        for p in list(self.model.encoder.parameters()) + list(self.model.predictor.parameters()):
            p.requires_grad = True
        for _ in range(self.local_steps):
            for x, y in self.train_loader:
                x = x.to(self.device)
                y = y.to(self.device).long()
                loss = self.ce_loss(self.model.predictor(self.model.encoder(x)), y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()


class ClientFedRep_Exp(ClientRPZ_NDA_Exp):
    def _epochs(self, n):
        for _ in range(n):
            for x, y in self.train_loader:
                x = x.to(self.device)
                y = y.to(self.device).long()
                loss = self.ce_loss(self.model.predictor(self.model.encoder(x)), y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

    def train(self):
        self.model.train()
        for p in self.model.decoder.parameters():
            p.requires_grad = False
        for p in self.model.encoder.parameters():
            p.requires_grad = False
        for p in self.model.predictor.parameters():
            p.requires_grad = True
        self._epochs(max(self.local_steps - 1, 1))
        for p in self.model.encoder.parameters():
            p.requires_grad = True
        for p in self.model.predictor.parameters():
            p.requires_grad = False
        self._epochs(1)
        for p in self.model.predictor.parameters():
            p.requires_grad = True


class ClientFedGH_Exp(ClientFedPer_Exp):
    def set_parameters(self, global_model):
        for gp, lp in zip(global_model.predictor.parameters(), self.model.predictor.parameters()):
            lp.data = gp.data.clone()

    def collect_protos(self):
        self.model.eval()
        sums, counts = {}, {}
        with torch.no_grad():
            for x, y in self.train_loader:
                rep = torch.flatten(self.model.encoder(x.to(self.device)), 1)
                for c in torch.unique(y).tolist():
                    m = (y == c).to(rep.device)
                    sums[c] = sums.get(c, 0) + rep[m].sum(0)
                    counts[c] = counts.get(c, 0) + int(m.sum())
        self.protos = {c: sums[c] / counts[c] for c in sums}


class ClientDRS_Exp(AttackMixin, ClientDRS):
    def __init__(self, args, id, train_samples, test_samples, exp_params=None):
        ClientDRS.__init__(self, args, id, train_samples, test_samples)
        if exp_params:
            self.init_attack(exp_params)
        else:
            self._set_attack_none()

    def _set_attack_none(self):
        self.attack_type = 'none'
        self.is_malicious = False
        self.current_round = 0
        self._injector = None


class ClientDRS_Sup_Exp(ClientDRS_Exp):
    def __init__(self, args, id, train_samples, test_samples, exp_params=None):
        super().__init__(args, id, train_samples, test_samples, exp_params)
        self.freeze_encoder_for_predictor = False
        opt = torch.optim.SGD if os.environ.get('FEDDRS_OPTIMIZER', 'adam') == 'sgd' else torch.optim.Adam
        self.opt_predictor = opt(
            list(self.model.encoder.parameters()) + list(self.model.predictor.parameters()),
            lr=self.learning_rate)


class ClientDRS_SupFullShare_Exp(ClientDRS_Sup_Exp):
    def set_parameters(self, global_model):
        super().set_parameters(global_model)
        for gp, lp in zip(global_model.predictor.parameters(),
                           self.model.predictor.parameters()):
            lp.data = gp.data.clone()


class ClientDitto_Exp(ClientRPZ_NDA_Exp):
    ditto_lambda = 1.0

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.pmodel = copy.deepcopy(self.model)
        opt = torch.optim.SGD if os.environ.get('BASELINE_OPTIMIZER', 'adam') == 'sgd' else torch.optim.Adam
        self.p_optimizer = opt(self.pmodel.parameters(), lr=self.learning_rate)

    def set_parameters(self, model):
        for gm, lm in ((model.encoder, self.model.encoder), (model.decoder, self.model.decoder),
                       (model.predictor, self.model.predictor)):
            for new_param, old_param in zip(gm.parameters(), lm.parameters()):
                old_param.data = new_param.data.clone()

    def _ce_epochs(self, model, optimizer, ref=None):
        model.train()
        for _ in range(self.local_steps):
            for x, y in self.train_loader:
                x = x.to(self.device)
                y = y.to(self.device).long()
                loss = self.ce_loss(model.predictor(model.encoder(x)), y)
                if ref is not None:
                    loss = loss + 0.5 * self.ditto_lambda * sum(
                        ((p - r) ** 2).sum() for p, r in zip(model.parameters(), ref))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def train(self):
        for p in self.model.decoder.parameters():
            p.requires_grad = False
        for p in self.pmodel.decoder.parameters():
            p.requires_grad = False
        w_t = [p.detach().clone() for p in self.model.parameters()]
        self._ce_epochs(self.pmodel, self.p_optimizer, ref=w_t)
        self._ce_epochs(self.model, self.optimizer)

    def test_metrics(self, model=None):
        return super().test_metrics(self.pmodel if model is None else model)

    def train_metrics(self, model=None):
        return super().train_metrics(self.pmodel if model is None else model)

    def get_local_f1(self) -> float:
        m, self.model = self.model, self.pmodel
        try:
            return super().get_local_f1()
        finally:
            self.model = m
