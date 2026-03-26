"""Server for FedProto — aggregates prototypes only, no encoder."""

from typing import Dict, List, Tuple
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

from .config import Config
from .data import ClientDataset


class Server:
    def __init__(self, cfg: Config, label_names: Dict[int, str]):
        self.cfg = cfg
        self.device = torch.device(cfg.client.device)
        self.label_names = label_names
        self.global_prototypes: Dict[int, torch.Tensor] = {}
        self.global_counts: Dict[int, int] = {}
        self.proto_variance: Dict[int, float] = {}

    def select_clients(self, clients: list) -> list:
        frac = self.cfg.server.client_fraction
        k = max(1, int(len(clients) * frac))
        return random.sample(clients, k)

    def aggregate_prototypes(
        self, client_payloads: List[Tuple[Dict[int, torch.Tensor], Dict[int, int]]]
    ) -> None:
        """Aggregate client prototypes with class-balanced weighting and momentum."""
        rare_threshold = self.cfg.server.rare_class_threshold
        trust_threshold = self.cfg.server.trust_threshold
        momentum = self.cfg.server.prototype_momentum
        epsilon = self.cfg.server.class_balance_epsilon

        collected: Dict[int, List[torch.Tensor]] = {}
        per_client_counts: Dict[int, List[int]] = {}
        count_sums: Dict[int, int] = {}

        for proto_dict, counts in client_payloads:
            for c, proto in proto_dict.items():
                p = proto.clone().to(self.device)
                cnt = counts.get(c, 1)
                if c not in collected:
                    collected[c] = [p]
                    per_client_counts[c] = [cnt]
                    count_sums[c] = cnt
                else:
                    collected[c].append(p)
                    per_client_counts[c].append(cnt)
                    count_sums[c] += cnt

        for c, proto_list in collected.items():
            total_cnt = count_sums.get(c, 0)

            if c in self.global_prototypes and total_cnt < rare_threshold:
                continue

            # Inverse-count weighted mean
            weights = torch.tensor(
                [1.0 / (cnt + epsilon) for cnt in per_client_counts[c]],
                device=self.device,
            )
            weights = weights / weights.sum()
            agg_proto = (torch.stack(proto_list) * weights.unsqueeze(1)).sum(dim=0)

            if c in self.global_prototypes:
                old = self.global_prototypes[c]

                cos_sim = float(F.cosine_similarity(old.unsqueeze(0), agg_proto.unsqueeze(0)).item())
                if total_cnt >= rare_threshold * 3 and cos_sim < trust_threshold:
                    continue

                drift = float(((agg_proto - old) ** 2).sum().item())
                old_var = self.proto_variance.get(c, drift)
                self.proto_variance[c] = 0.9 * old_var + 0.1 * drift

                var_ratio = drift / max(old_var, 1e-8)
                effective_momentum = min(momentum + 0.1 * max(var_ratio - 2.0, 0.0), 0.95)

                self.global_prototypes[c] = effective_momentum * old + (1 - effective_momentum) * agg_proto
            else:
                self.global_prototypes[c] = agg_proto
                self.proto_variance[c] = 0.0

            self.global_counts[c] = total_cnt

    def optimize_prototypes(self) -> None:
        """Server-side prototype optimization: alignment-free separation via contrastive loss."""
        steps = self.cfg.server.proto_optimize_steps
        lr = self.cfg.server.proto_optimize_lr
        margin = self.cfg.server.separation_margin

        if not self.global_prototypes or steps <= 0:
            return

        proto_ids = sorted(self.global_prototypes.keys())
        K = len(proto_ids)
        if K < 2:
            return

        # Anchor prototypes (pre-optimization) for alignment
        anchors = torch.stack([self.global_prototypes[c].clone() for c in proto_ids]).to(self.device)

        proto_params = nn.Parameter(anchors.clone())
        opt = AdamW([proto_params], lr=lr)

        for _ in range(steps):
            opt.zero_grad()

            # Alignment: stay close to aggregated positions
            align_loss = ((proto_params - anchors) ** 2).sum(dim=-1).mean()

            # Separation: push apart
            diff = proto_params.unsqueeze(0) - proto_params.unsqueeze(1)
            dists = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
            eye_mask = 1.0 - torch.eye(K, device=self.device)
            hinge = torch.clamp(margin - dists, min=0.0)
            sep_loss = ((hinge ** 2) * eye_mask).sum() / eye_mask.sum()

            loss = align_loss + 0.5 * sep_loss
            loss.backward()
            opt.step()

        with torch.no_grad():
            for i, c in enumerate(proto_ids):
                self.global_prototypes[c] = proto_params[i].detach()

    def get_state(self) -> Dict:
        return {
            "prototypes": {self.label_names.get(c, f"class_{c}"): v.cpu().tolist()
                           for c, v in self.global_prototypes.items()},
            "counts": {self.label_names.get(c, f"class_{c}"): cnt
                       for c, cnt in self.global_counts.items()},
        }
