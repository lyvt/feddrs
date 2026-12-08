import copy
import os
import torch
import torch.nn as nn
import numpy as np
from utils.data_utils import read_client_data
from torch.utils.data import DataLoader
from sklearn import metrics


class ClientRPZ(object):
    def __init__(self, args, id, train_samples, test_samples):
        self.model = copy.deepcopy(args.model)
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

        self.ce_loss = nn.CrossEntropyLoss()
        self.re_loss = nn.MSELoss()
        self.global_model = copy.deepcopy(self.model)
        opt = torch.optim.SGD if os.environ.get('BASELINE_OPTIMIZER', 'adam') == 'sgd' else torch.optim.Adam
        self.optimizer = opt(self.model.parameters(), lr=self.learning_rate)
        self.data_type = args.data_type
        self.train_loader = self.load_train_data()
        self.test_loader = self.load_test_data()
        
        self.previous_z = None
        self.current_z = None

    def train(self):
        self.model.train()

        for param in self.model.predictor.parameters():
            param.requires_grad = False
        for param in self.model.encoder.parameters():
            param.requires_grad = True
        for param in self.model.decoder.parameters():
            param.requires_grad = True

        for epoch in range(self.local_steps):
            for i, (x, y) in enumerate(self.train_loader):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device).long()
                _, x_reconstruction = self.model(x)
                re_loss = self.re_loss(x_reconstruction, x)
                self.optimizer.zero_grad()
                re_loss.backward()
                self.optimizer.step()

        for param in self.model.decoder.parameters():
            param.requires_grad = False
        for param in self.model.encoder.parameters():
            param.requires_grad = True
        for param in self.model.predictor.parameters():
            param.requires_grad = True

        for epoch in range(self.local_steps):
            for i, (x, y) in enumerate(self.train_loader):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device).long()
                output, _ = self.model(x)
                ce_loss = self.ce_loss(output, y)
                self.optimizer.zero_grad()
                ce_loss.backward()
                self.optimizer.step()

    def compute_representation_vector(self):
        self.model.eval()
        all_representations = []
        
        with torch.no_grad():
            for x, y in self.train_loader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                
                z = self.model.encoder(x)
                all_representations.append(z.detach().cpu())
        
        if all_representations:
            all_z = torch.cat(all_representations, dim=0)
            z_k = torch.mean(all_z, dim=0)
            return z_k
        else:
            return None

    def get_representation_vector(self):
        if self.current_z is not None:
            self.previous_z = self.current_z.clone()
        
        self.current_z = self.compute_representation_vector()
        
        return self.current_z

    def load_train_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        poison_attack_str = str(self.poison_attack)
        train_data = read_client_data(self.dataset, self.id, partition=self.pat, alpha=self.alpha, data_type='train', type=self.data_type, poison_attack=poison_attack_str)
        return DataLoader(train_data, batch_size, drop_last=True, shuffle=False)

    def load_test_data(self, batch_size=1):
        if batch_size is None:
            batch_size = self.batch_size
        poison_attack_str = str(self.poison_attack)
        test_data = read_client_data(self.dataset, self.id, partition=self.pat, alpha=self.alpha, data_type='test', type=self.data_type, poison_attack=poison_attack_str)
        return DataLoader(test_data, batch_size, drop_last=True, shuffle=False)

    def test_metrics(self, model=None):
        if model is None:
            model = self.model
        
        y_true = []
        y_predict = []

        with torch.no_grad():
            for x, y in self.test_loader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device).long()
                output, x_reconstruction = model(x)
                y_predict.append(torch.argmax(output, dim=1).detach().cpu().numpy())
                y_true.append(y.detach().cpu().numpy())

        y_predict = np.concatenate(y_predict, axis=0)
        y_true = np.concatenate(y_true, axis=0)

        acc = metrics.accuracy_score(y_true, y_predict)
        precision = metrics.precision_score(y_true, y_predict, average='macro')
        recall = metrics.recall_score(y_true, y_predict, average='macro')
        f1 = metrics.f1_score(y_true, y_predict, average='macro')
        test_num = len(y_predict)

        return acc, precision, recall, f1, test_num

    def train_metrics(self, model=None):
        if model is None:
            model = self.model
        model.eval()
        list_loss = []
        
        with torch.no_grad():
            for x, y in self.train_loader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device).long()
                output, x_reconstruction = model(x)
                ce_loss = self.ce_loss(output, y)
                re_loss = self.re_loss(x_reconstruction, x)
                loss = ce_loss + re_loss
                list_loss.append(loss.item())
        return list_loss

    def set_parameters(self, model):
        for new_param, old_param in zip(model.decoder.parameters(), self.model.decoder.parameters()):
            old_param.data = new_param.data.clone()
        for new_param, old_param in zip(model.encoder.parameters(), self.model.encoder.parameters()):
            old_param.data = new_param.data.clone()
