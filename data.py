import os
import glob
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from .config import DataConfig, EpisodicConfig
from .preprocess import PreprocessingPipeline


@dataclass
class ClientDataset:
    features: torch.Tensor
    labels: torch.Tensor
    label_counts: Dict[int, int]
    eligible_classes: List[int]
    label_names: Dict[int, str]
    client_id: str

    def to_device(self, device: torch.device) -> "ClientDataset":
        return ClientDataset(
            features=self.features.to(device),
            labels=self.labels.to(device),
            label_counts=self.label_counts,
            eligible_classes=self.eligible_classes,
            label_names=self.label_names,
            client_id=self.client_id,
        )


@dataclass
class TabularDataset:
    features: torch.Tensor
    labels: torch.Tensor
    label_names: Dict[int, str]

    def to_device(self, device: torch.device) -> "TabularDataset":
        return TabularDataset(
            features=self.features.to(device),
            labels=self.labels.to(device),
            label_names=self.label_names,
        )


def load_clients(
    data_cfg: DataConfig,
    episodic_cfg: EpisodicConfig,
) -> Tuple[List[ClientDataset], Dict[str, int], Dict[int, str], PreprocessingPipeline]:
    """Load client CSVs, fit global preprocessing, return per-client datasets."""
    client_files = sorted(glob.glob(os.path.join(data_cfg.client_dir, "client_*.csv")))
    if not client_files:
        raise FileNotFoundError(f"No client CSVs found in {data_cfg.client_dir}")

    raw_clients: List[pd.DataFrame] = []
    kept_files: List[str] = []

    for path in client_files:
        df = pd.read_csv(path)
        if len(df) < data_cfg.min_client_size:
            continue
        if len(df) > data_cfg.max_client_size:
            df = df.sample(data_cfg.max_client_size, random_state=42)
        raw_clients.append(df)
        kept_files.append(path)

    if not raw_clients:
        raise ValueError("No valid clients after filtering")

    all_data = pd.concat(raw_clients, ignore_index=True)

    # Discover all labels from train + test
    all_labels = set(all_data[data_cfg.label_col].unique())
    if os.path.exists(data_cfg.test_path):
        test_labels = pd.read_csv(data_cfg.test_path, usecols=[data_cfg.label_col])[data_cfg.label_col].unique()
        all_labels.update(test_labels)

    pipeline = PreprocessingPipeline(
        near_constant_threshold=data_cfg.near_constant_threshold,
        leakage_threshold=data_cfg.leakage_threshold,
        pca_variance_ratio=data_cfg.pca_variance_ratio,
        pca_whiten=data_cfg.pca_whiten,
    )
    pipeline.fit(all_data, label_col=data_cfg.label_col, all_labels=sorted(all_labels))

    label_to_id = pipeline.label_to_id
    id_to_label = pipeline.id_to_label

    min_samples = episodic_cfg.min_class_samples

    client_datasets: List[ClientDataset] = []
    for df, path in zip(raw_clients, kept_files):
        arr = pipeline.transform(df)
        features = torch.tensor(arr, dtype=torch.float32)

        label_ids = pipeline.encode_labels(df[data_cfg.label_col])
        labels = torch.tensor(label_ids, dtype=torch.long)

        unique_ids, unique_counts = np.unique(label_ids, return_counts=True)
        counts = {int(uid): int(cnt) for uid, cnt in zip(unique_ids, unique_counts)}
        eligible = [lid for lid, cnt in counts.items() if cnt >= min_samples]

        client = ClientDataset(
            features=features,
            labels=labels,
            label_counts=counts,
            eligible_classes=eligible,
            label_names=id_to_label,
            client_id=os.path.splitext(os.path.basename(path))[0],
        )
        client_datasets.append(client)

    return client_datasets, label_to_id, id_to_label, pipeline


def load_test_set(data_cfg: DataConfig, pipeline: PreprocessingPipeline) -> TabularDataset:
    df = pd.read_csv(data_cfg.test_path)
    x = pipeline.transform(df)
    features = torch.tensor(x, dtype=torch.float32)
    label_ids = pipeline.encode_labels(df[data_cfg.label_col])
    labels = torch.tensor(label_ids, dtype=torch.long)
    return TabularDataset(features=features, labels=labels, label_names=pipeline.id_to_label)
