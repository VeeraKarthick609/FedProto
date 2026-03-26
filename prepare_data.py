"""
Data preparation for Federated ProtoNets.

Raw CICIDS2017 CSVs -> clean columns -> train/test split -> Dirichlet client partitioning.

Usage:
    python -m protonets.prepare_data
    python -m protonets.prepare_data --raw_dir data/MachineLearningCVE --num_clients 10
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Step 1: Load & clean raw CICIDS2017 ─────────────────────────────────────

def load_raw_data(raw_dir: str) -> pd.DataFrame:
    """Load all CSVs from the raw CICIDS2017 directory and concatenate."""
    csv_files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    dfs = []
    for fname in csv_files:
        path = os.path.join(raw_dir, fname)
        df = pd.read_csv(path)
        dfs.append(df)
        print(f"  Loaded {fname}: {len(df)} rows")

    full_df = pd.concat(dfs, ignore_index=True)

    # Clean column names: strip whitespace, lowercase, spaces -> underscores
    full_df.columns = full_df.columns.str.strip().str.lower().str.replace(" ", "_")

    print(f"Total: {len(full_df)} rows, {len(full_df.columns)} columns")
    print(f"Labels: {sorted(full_df['label'].unique())}")
    return full_df


# ── Step 2: Train/test split ────────────────────────────────────────────────

def split_train_test(df: pd.DataFrame, test_size: float = 0.1,
                     seed: int = 42) -> tuple:
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label"]
    )
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")
    return train_df, test_df


# ── Step 3: Dirichlet client partitioning ───────────────────────────────────

def dirichlet_split(
    train_df: pd.DataFrame,
    num_clients: int = 10,
    alpha: float = 0.5,
    alpha_benign: float = 0.2,
    availability_prob: float = 0.6,
    benign_label: str = "BENIGN",
    benign_min_ratio: float = 0.55,
    min_clients_per_label: int = 1,
    client_bias_sigma: float = 0.6,
    label_bias_sigma: float = 0.3,
    force_missing: bool = True,
    min_client_size: int = 5000,
    max_client_size: int = 50000,
    min_class_samples: int = 20,
    seed: int = 42,
) -> list:
    """Dirichlet-based non-IID client partitioning.

    - Non-BENIGN labels distributed via Dirichlet with random availability masks
    - BENIGN enforced as majority in each client (benign_min_ratio)
    - Safety filters: min/max client size, min samples per class
    """
    rng = np.random.default_rng(seed)
    labels = train_df["label"].unique()

    if benign_label not in labels:
        raise ValueError(f"{benign_label} not found in labels")

    client_dfs = [pd.DataFrame(columns=train_df.columns) for _ in range(num_clients)]
    client_bias = rng.lognormal(mean=0.0, sigma=client_bias_sigma, size=num_clients)

    def _sample_client_mask():
        mask = rng.random(num_clients) < availability_prob
        if mask.sum() < min_clients_per_label:
            pick = rng.choice(num_clients, size=min_clients_per_label, replace=False)
            mask[pick] = True
        if force_missing and mask.all():
            mask[rng.integers(0, num_clients)] = False
        return mask

    # Split non-BENIGN labels
    for label in labels:
        if label == benign_label:
            continue

        label_data = train_df[train_df["label"] == label].sample(frac=1, random_state=seed)
        mask = _sample_client_mask()
        available_idx = np.where(mask)[0]

        label_bias = rng.lognormal(mean=0.0, sigma=label_bias_sigma, size=num_clients)
        alpha_vec = alpha * client_bias[available_idx] * label_bias[available_idx]
        proportions = rng.dirichlet(alpha_vec)
        counts = (proportions * len(label_data)).astype(int)

        diff = len(label_data) - counts.sum()
        if diff > 0:
            counts[counts.argmax()] += diff

        start = 0
        for j, ci in enumerate(available_idx):
            end = start + counts[j]
            if end > start:
                client_dfs[ci] = pd.concat(
                    [client_dfs[ci], label_data.iloc[start:end]], ignore_index=True
                )
            start = end

    # Allocate BENIGN — enforce majority ratio per client
    benign_data = train_df[train_df["label"] == benign_label].sample(frac=1, random_state=seed)
    non_benign_totals = np.array([len(df) for df in client_dfs])

    ratio = benign_min_ratio / (1.0 - benign_min_ratio)
    required = np.maximum(np.ceil(ratio * non_benign_totals).astype(int), 1)
    counts = required.copy()
    remaining = len(benign_data) - counts.sum()

    if remaining > 0:
        label_bias = rng.lognormal(mean=0.0, sigma=label_bias_sigma, size=num_clients)
        alpha_vec = alpha_benign * client_bias * label_bias
        proportions = rng.dirichlet(alpha_vec)
        add_counts = (proportions * remaining).astype(int)
        diff = remaining - add_counts.sum()
        if diff > 0:
            add_counts[add_counts.argmax()] += diff
        counts += add_counts

    start = 0
    for i in range(num_clients):
        end = start + counts[i]
        if end > start:
            client_dfs[i] = pd.concat(
                [client_dfs[i], benign_data.iloc[start:end]], ignore_index=True
            )
        start = end

    # Safety post-processing
    cleaned = []
    for df in client_dfs:
        if len(df) == 0:
            continue
        vc = df["label"].value_counts()
        valid = vc[vc >= min_class_samples].index
        df = df[df["label"].isin(valid)]
        if len(df) < min_client_size:
            continue
        if len(df) > max_client_size:
            df = df.sample(max_client_size, random_state=seed)
        cleaned.append(df.reset_index(drop=True))

    sizes = [len(c) for c in cleaned]
    print(f"Clients kept: {len(cleaned)}/{num_clients}")
    if sizes:
        print(f"  min={min(sizes)}, max={max(sizes)}, mean={int(np.mean(sizes))}")

    return cleaned


# ── Step 4: Save to disk ────────────────────────────────────────────────────

def save_client_csvs(client_dfs: list, csv_dir: str, plot_dir: str):
    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    for i, df in enumerate(client_dfs):
        df.to_csv(os.path.join(csv_dir, f"client_{i}.csv"), index=False)

        counts = df["label"].value_counts().sort_values()
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = plt.cm.tab20.colors
        bars = ax.barh(counts.index, counts.values,
                       color=[colors[j % len(colors)] for j in range(len(counts))])
        ax.set_xscale("log")
        ax.set_title(f"Client {i} Label Distribution")
        ax.set_xlabel("Count (log)")
        for b in bars:
            w = b.get_width()
            ax.text(w, b.get_y() + b.get_height() / 2, str(int(w)),
                    va="center", ha="left", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f"client_{i}_label_dist.png"), dpi=150)
        plt.close(fig)

    print(f"Saved {len(client_dfs)} clients to {csv_dir}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Prepare CICIDS2017 data for Federated ProtoNets")
    p.add_argument("--raw_dir", default="data/MachineLearningCVE",
                   help="Directory with raw CICIDS2017 CSVs")
    p.add_argument("--out_dir", default="data/processed",
                   help="Output directory for processed data")
    p.add_argument("--num_clients", type=int, default=10)
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Dirichlet concentration (lower = more non-IID)")
    p.add_argument("--test_size", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading raw data...")
    full_df = load_raw_data(args.raw_dir)

    full_path = os.path.join(args.out_dir, "full_data.csv")
    full_df.to_csv(full_path, index=False)
    print(f"Saved {full_path}")

    print("\nSplitting train/test...")
    train_df, test_df = split_train_test(full_df, test_size=args.test_size, seed=args.seed)
    train_df.to_csv(os.path.join(args.out_dir, "train_data.csv"), index=False)
    test_df.to_csv(os.path.join(args.out_dir, "test_data.csv"), index=False)

    print("\nPartitioning into clients (Dirichlet)...")
    client_dfs = dirichlet_split(
        train_df,
        num_clients=args.num_clients,
        alpha=args.alpha,
        seed=args.seed,
    )

    save_client_csvs(
        client_dfs,
        csv_dir=os.path.join(args.out_dir, "clients"),
        plot_dir=os.path.join(args.out_dir, "client_plots"),
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
