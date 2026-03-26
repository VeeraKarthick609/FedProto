"""Client trainer for FedProto — each client owns a persistent local encoder.
Only prototypes are exchanged with the server."""

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

from .config import Config
from .data import ClientDataset
from .model import TabularEncoder, euclidean_dist
from .sampler import EpisodicSampler


def _focal_loss(logits: torch.Tensor, targets: torch.Tensor,
                gamma: float = 2.0) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    probs = torch.exp(log_probs)
    target_log_prob = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    target_prob = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    focal_weight = (1.0 - target_prob) ** gamma
    return -(focal_weight * target_log_prob).mean()


def _separation_loss(prototypes: List[torch.Tensor], margin: float = 2.0) -> torch.Tensor:
    K = len(prototypes)
    if K < 2:
        return torch.tensor(0.0, device=prototypes[0].device)
    proto_stack = torch.stack(prototypes)
    diff = proto_stack.unsqueeze(0) - proto_stack.unsqueeze(1)
    dists = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
    mask = 1.0 - torch.eye(K, device=proto_stack.device)
    hinge = torch.clamp(margin - dists, min=0.0)
    return ((hinge ** 2) * mask).sum()


def _compactness_loss(support_emb: torch.Tensor, support_y: torch.Tensor,
                      prototypes: List[torch.Tensor],
                      proto_labels: List[torch.Tensor]) -> torch.Tensor:
    total = torch.tensor(0.0, device=support_emb.device)
    count = 0
    for pi, c in enumerate(proto_labels):
        mask = support_y == c
        if mask.sum() == 0:
            continue
        diff = support_emb[mask] - prototypes[pi].unsqueeze(0)
        total = total + (diff ** 2).sum()
        count += int(mask.sum().item())
    return total / max(count, 1)


class ClientTrainer:
    """Persistent local trainer — encoder lives across rounds."""

    def __init__(self, dataset: ClientDataset, cfg: Config, device: torch.device, seed: int = 0):
        self.dataset = dataset.to_device(device)
        self.cfg = cfg
        self.device = device
        self.seed = seed

        # Each client has its OWN encoder
        input_dim = dataset.features.shape[1]
        self.encoder = TabularEncoder(
            input_dim,
            dropout=cfg.client.dropout,
            init_temperature=cfg.episodic.proto_temperature,
        ).to(device)

    def run_round(
        self,
        global_prototypes: Dict[int, torch.Tensor],
        current_round: int = 0,
        total_rounds: int = 400,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, int], dict]:
        """Run one round of local episodic training.

        Args:
            global_prototypes: server's aggregated prototypes (used for regularization)
            current_round: current round number (1-indexed)
            total_rounds: total number of rounds

        Returns:
            prototypes: class_id -> prototype vector (computed over full local data)
            counts: class_id -> sample count
            stats: training statistics
        """
        sampler = EpisodicSampler(self.dataset, self.cfg.episodic, self.seed + current_round)
        self.encoder.train()

        # LR schedule
        if self.cfg.client.use_cosine_annealing:
            lr = self.cfg.client.min_lr + 0.5 * (self.cfg.client.learning_rate - self.cfg.client.min_lr) * \
                 (1 + math.cos(math.pi * current_round / total_rounds))
        else:
            lr = self.cfg.client.learning_rate

        opt = AdamW(self.encoder.parameters(), lr=lr, weight_decay=self.cfg.client.weight_decay)

        sep_weight = self.cfg.episodic.separation_weight
        sep_margin = self.cfg.episodic.separation_margin
        compact_weight = self.cfg.episodic.compactness_weight
        tau = self.cfg.episodic.logit_adjust_tau
        focal_gamma = self.cfg.episodic.focal_gamma
        global_reg = self.cfg.episodic.global_proto_reg

        total_loss = 0.0
        total_sep = 0.0
        total_compact = 0.0
        total_reg = 0.0
        total_episodes = self.cfg.episodic.local_epochs * self.cfg.episodic.episodes_per_round

        for ep in range(1, total_episodes + 1):
            print(f"\r    Episode {ep}/{total_episodes} (lr={lr:.2e})", end=" ", flush=True)

            support_x, support_y, query_x, query_y = sampler.sample_episode()
            support_x = support_x.to(self.device)
            support_y = support_y.to(self.device)
            query_x = query_x.to(self.device)
            query_y = query_y.to(self.device)

            opt.zero_grad()
            support_emb = self.encoder(support_x)
            query_emb = self.encoder(query_x)

            # Build prototypes from support set
            prototypes = []
            proto_labels = []
            for c in torch.unique(support_y):
                prototypes.append(support_emb[support_y == c].mean(dim=0))
                proto_labels.append(c)

            # Prototype rectification
            shift = 0.5 * (query_emb.mean(dim=0) - support_emb.mean(dim=0))
            prototypes = [p + shift for p in prototypes]

            prototypes_t = torch.stack(prototypes)
            proto_labels_t = torch.stack(proto_labels)

            # Map query labels to prototype indices
            target_indices = torch.zeros_like(query_y)
            for idx, c in enumerate(proto_labels_t):
                target_indices[query_y == c] = idx

            # Distance-based logits
            dists = euclidean_dist(query_emb, prototypes_t)
            logits = -dists / self.encoder.temperature

            # Logit adjustment
            if tau > 0:
                total_support = support_y.size(0)
                priors = []
                for c in proto_labels_t:
                    priors.append((support_y == c).sum().float() / total_support)
                log_priors = torch.log(torch.stack(priors).clamp(min=1e-8)).unsqueeze(0)
                logits = logits - tau * log_priors

            loss = _focal_loss(logits, target_indices, gamma=focal_gamma)

            # Separation loss
            if sep_weight > 0:
                sl = _separation_loss(prototypes, margin=sep_margin)
                loss = loss + sep_weight * sl
                total_sep += sl.item()

            # Compactness loss
            if compact_weight > 0:
                cl = _compactness_loss(support_emb, support_y, prototypes, proto_labels)
                loss = loss + compact_weight * cl
                total_compact += cl.item()

            # Global prototype regularization: pull local protos toward global
            if global_reg > 0 and global_prototypes:
                reg_loss = torch.tensor(0.0, device=self.device)
                reg_count = 0
                for pi, c in enumerate(proto_labels_t):
                    c_int = int(c.item())
                    if c_int in global_prototypes:
                        g_proto = global_prototypes[c_int].to(self.device)
                        reg_loss = reg_loss + ((prototypes[pi] - g_proto) ** 2).sum()
                        reg_count += 1
                if reg_count > 0:
                    reg_loss = reg_loss / reg_count
                    loss = loss + global_reg * reg_loss
                    total_reg += reg_loss.item()

            loss.backward()
            nn.utils.clip_grad_norm_(self.encoder.parameters(), self.cfg.client.grad_clip)
            opt.step()

            total_loss += loss.item()

        print()

        stats = {
            "loss": total_loss / max(total_episodes, 1),
            "lr": lr,
            "sep_loss": total_sep / max(total_episodes, 1),
            "compact_loss": total_compact / max(total_episodes, 1),
            "global_reg": total_reg / max(total_episodes, 1),
        }

        # Compute prototypes over full local dataset
        self.encoder.eval()
        with torch.no_grad():
            embeddings = self.encoder(self.dataset.features)

        prototypes_out = {}
        counts = {}
        for c in torch.unique(self.dataset.labels):
            mask = self.dataset.labels == c
            cnt = int(mask.sum().item())
            counts[int(c.item())] = cnt
            if cnt >= self.cfg.episodic.min_class_samples:
                prototypes_out[int(c.item())] = embeddings[mask].mean(dim=0).cpu()

        return prototypes_out, counts, stats
