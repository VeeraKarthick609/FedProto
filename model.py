import math
from typing import Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class TabularEncoder(nn.Module):
    def __init__(self, input_dim: int, dropout: float = 0.2, init_temperature: float = 0.3):
        super().__init__()
        self.input_dim = input_dim
        self.fc1 = nn.Linear(input_dim, 256)
        self.ln1 = nn.LayerNorm(256)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        self.res_fc1 = nn.Linear(256, 256)
        self.res_act = nn.GELU()
        self.res_fc2 = nn.Linear(256, 256)

        self.ln2 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)

        self.log_temperature = nn.Parameter(torch.tensor(math.log(init_temperature)))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(min=0.01, max=2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.fc1(x)
        z = self.ln1(z)
        z = self.act(z)
        z = self.dropout(z)

        residual = z
        z = self.res_fc1(z)
        z = self.res_act(z)
        z = self.res_fc2(z)
        z = z + residual

        z = self.ln2(z)
        z = self.fc2(z)
        z = self.act(z)
        z = self.fc3(z)

        z = F.normalize(z, p=2, dim=-1)
        return z


def euclidean_dist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distance between x [n, d] and y [m, d] -> [n, m]."""
    x_norm = (x ** 2).sum(dim=1, keepdim=True)
    y_norm = (y ** 2).sum(dim=1).unsqueeze(0)
    cross = torch.matmul(x, y.t())
    return x_norm + y_norm - 2 * cross


def compute_class_prototypes(embeddings: torch.Tensor, labels: torch.Tensor) -> Dict[int, torch.Tensor]:
    prototypes = {}
    for c in torch.unique(labels):
        prototypes[int(c.item())] = embeddings[labels == c].mean(dim=0)
    return prototypes
