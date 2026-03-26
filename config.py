from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class EpisodicConfig:
    n_way: int = 15
    shot_choices: List[int] = field(default_factory=lambda: [5, 10])
    query_per_class: int = 15
    episodes_per_round: int = 200
    local_epochs: int = 1
    min_class_samples: int = 5
    focal_gamma: float = 2.0
    logit_adjust_tau: float = 1.0
    separation_weight: float = 0.3
    separation_margin: float = 1.5
    compactness_weight: float = 0.2
    proto_temperature: float = 0.3
    global_proto_reg: float = 0.5  # weight for global prototype regularization


@dataclass
class ClientConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    dropout: float = 0.2
    device: str = "cpu"
    use_cosine_annealing: bool = True
    min_lr: float = 1e-5


@dataclass
class ServerConfig:
    prototype_momentum: float = 0.6
    client_fraction: float = 0.7
    rounds: int = 400
    separation_weight: float = 0.3
    separation_margin: float = 1.5
    rare_class_threshold: int = 3
    trust_threshold: float = 0.2
    class_balance_epsilon: float = 1.0
    proto_optimize_steps: int = 50
    proto_optimize_lr: float = 0.01


@dataclass
class DataConfig:
    client_dir: str = "data/processed/clients"
    test_path: str = "data/processed/test_data.csv"
    label_col: str = "label"
    min_client_size: int = 5000
    max_client_size: int = 50000
    pca_variance_ratio: float = 0.99
    pca_whiten: bool = True
    leakage_threshold: float = 0.95
    near_constant_threshold: float = 0.995


@dataclass
class EvalConfig:
    few_shot_support: List[int] = field(default_factory=lambda: [1, 5])


@dataclass
class Config:
    episodic: EpisodicConfig = field(default_factory=EpisodicConfig)
    client: ClientConfig = field(default_factory=ClientConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> Dict:
        return {
            "episodic": self.episodic.__dict__,
            "client": self.client.__dict__,
            "server": self.server.__dict__,
            "data": self.data.__dict__,
            "eval": self.eval.__dict__,
        }
