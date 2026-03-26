from typing import Tuple
import numpy as np
import torch

from .config import EpisodicConfig
from .data import ClientDataset


class EpisodicSampler:
    def __init__(self, client: ClientDataset, cfg: EpisodicConfig, seed: int = 0):
        self.client = client
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.class_indices = {}
        for c in torch.unique(client.labels):
            c_int = int(c.item())
            idx = torch.nonzero(client.labels == c, as_tuple=False).squeeze(1).tolist()
            self.class_indices[c_int] = idx

    def sample_episode(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        eligible = self.client.eligible_classes
        if not eligible:
            eligible = list(self.class_indices.keys())

        n_way = min(self.cfg.n_way, len(eligible))

        # Inverse-sqrt-frequency weighting
        pool_counts = np.array([len(self.class_indices.get(c, [])) for c in eligible], dtype=np.float64)
        pool_counts = np.maximum(pool_counts, 1.0)
        weights = 1.0 / np.sqrt(pool_counts)
        weights = weights / weights.sum()

        chosen = list(self.rng.choice(eligible, size=n_way, replace=False, p=weights))

        shot = int(self.rng.choice(self.cfg.shot_choices))
        query = self.cfg.query_per_class

        support_x, support_y, query_x, query_y = [], [], [], []

        for c in chosen:
            idx = self.class_indices[c]
            if not idx:
                continue

            if len(idx) >= shot + query:
                sampled = self.rng.choice(idx, size=shot + query, replace=False)
                s_idx = sampled[:shot]
                q_idx = sampled[shot:]
            else:
                s_idx = self.rng.choice(idx, size=shot, replace=len(idx) < shot)
                remaining = [i for i in idx if i not in s_idx]
                if len(remaining) >= query:
                    q_idx = self.rng.choice(remaining, size=query, replace=False)
                else:
                    q_idx = list(remaining)
                    q_idx += self.rng.choice(idx, size=query - len(q_idx), replace=True).tolist()

            support_x.append(self.client.features[s_idx])
            support_y.append(torch.full((len(s_idx),), c, dtype=torch.long))
            query_x.append(self.client.features[q_idx])
            query_y.append(torch.full((len(q_idx),), c, dtype=torch.long))

        return (torch.cat(support_x), torch.cat(support_y),
                torch.cat(query_x), torch.cat(query_y))
