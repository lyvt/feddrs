import copy
import torch
import torch.nn as nn
import numpy as np
from utils.data_utils import read_client_data
from torch.utils.data import DataLoader
from sklearn import metrics


class ClientGPPFL(object):
    def __init__(self, args, id, train_samples, test_samples):
        self.model = copy.deepcopy(args.model)
        self.global_model = copy.deepcopy(args.model)

        self.pat = args.patition
        self.alpha = args.alpha_dir
        self.poison_attack = args.poison_attack
        self.dataset = args.dataset
        self.device = args.device
        self.id = id

        self.train_samples = train_samples
        self.test_samples = test_samples
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.local_steps = args.local_steps

        self.loss = nn.CrossEntropyLoss()

        self.train_loader = self.load_train_data()
        self.test_loader = self.load_test_data()

        self.local_gradient = None
        self.global_loss = 0.0

    def load_train_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        train_data = read_client_data(self.dataset, self.id, partition=self.pat,
                                      alpha=self.alpha, data_type='train',
                                      poison_attack=self.poison_attack)
        return DataLoader(train_data, batch_size, drop_last=True, shuffle=False)

    def load_test_data(self, batch_size=1):
        if batch_size is None:
            batch_size = self.batch_size
        test_data = read_client_data(self.dataset, self.id, partition=self.pat,
                                     alpha=self.alpha, data_type='test',
                                     poison_attack=self.poison_attack)
        return DataLoader(test_data, batch_size, drop_last=True, shuffle=False)

    def train(self):

        self.global_loss = self._compute_loss(self.global_model)

        global_flat = self._params_to_vector(self.global_model).detach().cpu()

        for new_p, p in zip(self.global_model.parameters(), self.model.parameters()):
            p.data = new_p.data.clone()

        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)

        for epoch in range(self.local_steps):
            for x, y in self.train_loader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device).long()
                output = self.model(x)
                if isinstance(output, tuple):
                    output = output[0]
                loss = self.loss(output, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        local_flat = self._params_to_vector(self.model).detach().cpu()
        self.local_gradient = (global_flat - local_flat) / self.learning_rate

    def set_parameters(self, model):
        for new_p, p in zip(model.parameters(), self.global_model.parameters()):
            p.data = new_p.data.clone()

    def build_personalized_model(self, d_flat, gamma):
        if self.local_gradient is None:
            for new_p, p in zip(self.global_model.parameters(), self.model.parameters()):
                p.data = new_p.data.clone()
            return

        gamma = float(np.clip(gamma, 0.0, 1.0))

        neg_g = -self.local_gradient.to(d_flat.device)
        d_personal = (neg_g - d_flat) * gamma + d_flat

        global_flat = self._params_to_vector(self.global_model).detach()
        new_flat = global_flat + self.learning_rate * d_personal.to(global_flat.device)

        self._vector_to_params(new_flat, self.model)

    def update_global_model(self, d_flat):
        global_flat = self._params_to_vector(self.global_model).detach()
        new_flat = global_flat + self.learning_rate * d_flat.to(global_flat.device)
        self._vector_to_params(new_flat, self.global_model)

    def test_metrics(self, model=None):
        if model is None:
            model = self.model
        model.eval()

        y_true, y_predict = [], []
        with torch.no_grad():
            for x, y in self.test_loader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device).long()
                output = model(x)
                if isinstance(output, tuple):
                    output = output[0]
                y_predict.append(torch.argmax(output, dim=1).detach().cpu().numpy())
                y_true.append(y.detach().cpu().numpy())

        y_predict = np.concatenate(y_predict, axis=0)
        y_true = np.concatenate(y_true, axis=0)

        acc = metrics.accuracy_score(y_true, y_predict)
        precision = metrics.precision_score(y_true, y_predict, average='macro', zero_division=0)
        recall = metrics.recall_score(y_true, y_predict, average='macro', zero_division=0)
        f1 = metrics.f1_score(y_true, y_predict, average='macro', zero_division=0)
        test_num = len(y_predict)

        return acc, precision, recall, f1, test_num

    def train_metrics(self, model=None):
        if model is None:
            model = self.model
        list_loss = []
        with torch.no_grad():
            for x, y in self.train_loader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device).long()
                output = model(x)
                if isinstance(output, tuple):
                    output = output[0]
                loss = self.loss(output, y)
                list_loss.append(loss.item())
        return list_loss

    @staticmethod
    def _params_to_vector(model):
        return torch.cat([p.data.view(-1) for p in model.parameters()])

    @staticmethod
    def _vector_to_params(vec, model):
        idx = 0
        for p in model.parameters():
            n = p.data.numel()
            p.data = vec[idx:idx + n].view_as(p.data).clone()
            idx += n

    def _compute_loss(self, model):
        model.eval()
        total_loss, count = 0.0, 0
        with torch.no_grad():
            for x, y in self.train_loader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device).long()
                output = model(x)
                if isinstance(output, tuple):
                    output = output[0]
                total_loss += self.loss(output, y).item()
                count += 1
        return total_loss / max(count, 1)
