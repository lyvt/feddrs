import torch
import torch.nn as nn
from math import sqrt
import pdb
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, n_features, num_classes):
        super(MLP, self).__init__()
        latent_size = round(sqrt(n_features)) + 1
        self.encoder = nn.Sequential(
            nn.Linear(n_features, round(n_features * 0.75)),
            nn.Tanh(),
            nn.Linear(round(n_features * 0.75), round(n_features * 0.5)),
            nn.Tanh(),
            nn.Linear(round(n_features * 0.5), latent_size),
        )

        self.predictor = nn.Sequential(nn.Linear(latent_size, round (latent_size / 2)),
                                       nn.ReLU(),
                                       nn.Linear(round (latent_size / 2), num_classes)
                                       )

    def forward(self, x):
        out = self.encoder(x)
        out = torch.flatten(out, 1)
        out = self.predictor(out)
        return out


class RPZ(nn.Module):
    def __init__(self, n_features, num_classes):
        super(RPZ, self).__init__()
        latent_size = round(sqrt(n_features)) + 1
        
        self.encoder = nn.Sequential(
            nn.Linear(n_features, round(n_features * 0.75)),
            nn.Tanh(),
            nn.Linear(round(n_features * 0.75), round(n_features * 0.5)),
            nn.Tanh(),
            nn.Linear(round(n_features * 0.5), latent_size),
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, round(n_features * 0.5)),
            nn.Tanh(),
            nn.Linear(round(n_features * 0.5), round(n_features * 0.75)),
            nn.Tanh(),
            nn.Linear(round(n_features * 0.75), n_features),
        )

        self.predictor = nn.Sequential(
            nn.Linear(latent_size, round(latent_size / 2)),
            nn.ReLU(),
            nn.Linear(round(latent_size / 2), num_classes)
        )

    def forward(self, x):
        latent = self.encoder(x)
        
        logits = self.predictor(latent)
        
        reconstruction = self.decoder(latent)
        
        return logits, reconstruction
        x_reconstruction = self.decoder(latent)
        out = torch.flatten(latent, 1)
        out = self.predictor(out)
        return out, x_reconstruction
    
    


    
    
    


    
class GPPFL_MLP(nn.Module):

    def __init__(self, n_features, num_classes):
        super(GPPFL_MLP, self).__init__()
        latent_size = round(sqrt(n_features)) + 1

        self.encoder = nn.Sequential(
            nn.Linear(n_features, round(n_features * 0.75)),
            nn.Tanh(),
            nn.Linear(round(n_features * 0.75), round(n_features * 0.5)),
            nn.Tanh(),
            nn.Linear(round(n_features * 0.5), latent_size),
        )

        self.predictor = nn.Sequential(
            nn.Linear(latent_size, round(latent_size / 2)),
            nn.ReLU(),
            nn.Linear(round(latent_size / 2), num_classes),
        )

    def forward(self, x):
        h = self.encoder(x)
        h = torch.flatten(h, 1)
        return self.predictor(h)
    


