# FedProtoNets

Federated Prototypical Networks for network intrusion detection on CICIDS2017.

Clients train **local encoders** with episodic few-shot learning and exchange **only class prototypes** with the server — no model weights are shared. This follows the [FedProto](https://arxiv.org/abs/2105.00243) communication paradigm applied to Prototypical Networks.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         Server                              │
│                                                             │
│   Aggregate client prototypes (inverse-count weighting,     │
│   momentum, trust filtering) -> global prototypes           │
│   Optimize prototypes (separation loss)                     │
│                                                             │
│          ▲ prototypes only          │ global prototypes      │
│          │                          ▼                        │
│  ┌───────┴───┐  ┌───────────┐  ┌───────────┐               │
│  │  Client 0 │  │  Client 1 │  │  Client N │  ...          │
│  │           │  │           │  │           │               │
│  │  Local    │  │  Local    │  │  Local    │               │
│  │  Encoder  │  │  Encoder  │  │  Encoder  │               │
│  │  (own)    │  │  (own)    │  │  (own)    │               │
│  └───────────┘  └───────────┘  └───────────┘               │
└─────────────────────────────────────────────────────────────┘
```

Each client keeps a **persistent local encoder** across rounds. During training, clients regularize their episode prototypes toward the server's global prototypes.

## Project Structure

```
protonets/
├── prepare_data.py   # Raw CICIDS2017 -> train/test split -> Dirichlet client partitioning
├── config.py         # All hyperparameters (episodic, client, server, data, eval)
├── preprocess.py     # clean -> log-transform -> robust scale -> PCA
├── data.py           # Load client CSVs + test set into tensors
├── model.py          # TabularEncoder (256D, L2-normalized, learnable temperature)
├── sampler.py        # Episodic sampler (n-way k-shot with inverse-frequency weighting)
├── client.py         # Client trainer (episodic training + global prototype regularization)
├── server.py         # Server (prototype aggregation + separation optimization)
├── federated.py      # Federated training loop
├── eval.py           # Global accuracy, few-shot accuracy, final evaluation
└── plotting.py       # Training curve plots
train_protonets.py    # CLI entry point
```

## Setup

```bash
pip install torch numpy pandas scikit-learn matplotlib
```

## Data Preparation

Download the [CICIDS2017 dataset](https://www.unb.ca/cic/datasets/ids-2017.html) and place the CSV files in `data/MachineLearningCVE/`.

Then run:

```bash
python -m protonets.prepare_data
```

This will:
1. Load and concatenate all raw CSVs
2. Clean column names
3. Split into 90% train / 10% test (stratified)
4. Partition training data into 10 non-IID clients using Dirichlet distribution (`alpha=0.5`)
5. Save to `data/processed/`

Options:

```bash
python -m protonets.prepare_data \
    --raw_dir data/MachineLearningCVE \
    --out_dir data/processed \
    --num_clients 10 \
    --alpha 0.5 \
    --test_size 0.1 \
    --seed 42
```

After preparation, the data directory looks like:

```
data/processed/
├── full_data.csv
├── train_data.csv
├── test_data.csv
├── clients/
│   ├── client_0.csv
│   ├── client_1.csv
│   └── ...
└── client_plots/
    ├── client_0_label_dist.png
    └── ...
```

## Training

```bash
python train_protonets.py --device cuda --rounds 100 --episodes 50
```

| Flag | Default | Description |
|---|---|---|
| `--rounds` | 100 | Federated rounds |
| `--episodes` | 50 | Episodes per round per client |
| `--client_fraction` | 0.7 | Fraction of clients selected per round |
| `--device` | cpu | `cpu` or `cuda` |
| `--seed` | 42 | Random seed |
| `--output` | `protonets_runs/history.json` | Path for training history |

Outputs are saved to `protonets_runs/`:

```
protonets_runs/
├── best_checkpoint.pt          # Best encoder + global prototypes
├── pipeline.pkl                # Fitted preprocessing pipeline
├── history.json                # Per-round metrics
├── classification_report.txt   # Final per-class precision/recall/F1
├── confusion_matrix.png        # Heatmap
├── train_loss.png
├── eval_accuracy.png
└── few_shot_accuracy.png
```

## How It Works

### Preprocessing Pipeline (`preprocess.py`)

Applied globally before client splitting:

1. Drop zero-variance and near-constant features
2. Clip outliers to [0.1, 99.9] percentiles
3. Remove label-leakage features (correlation > 0.95)
4. Log-transform heavy-tailed features (skewness > 2)
5. Robust scaling (median/IQR)
6. PCA to 99% explained variance with whitening

BENIGN is kept as a single class (no sub-clustering).

### Episodic Training (`client.py`)

Each round, every selected client:

1. Samples n-way k-shot episodes from its local data
2. Encodes support and query sets with its local encoder
3. Builds prototypes from support embeddings
4. Applies prototype rectification (shift = 0.5 * (query_mean - support_mean))
5. Computes loss:
   - **Focal loss** on distance-based logits
   - **Logit adjustment** to debias toward majority classes
   - **Separation loss** (margin-based hinge between prototypes)
   - **Compactness loss** (intra-class embedding spread)
   - **Global prototype regularization** (pull local prototypes toward server's global prototypes)
6. Computes full-dataset prototypes and sends them to the server

### Server Aggregation (`server.py`)

The server receives only prototypes from clients. No encoder weights are exchanged.

1. **Inverse-count weighted aggregation** — clients with fewer samples for a class get more weight
2. **Momentum update** — exponential moving average with adaptive momentum
3. **Trust filtering** — reject prototype updates that diverge too much (cosine similarity check)
4. **Prototype optimization** — server-side contrastive loss to push global prototypes apart while keeping them near their aggregated positions

### Evaluation (`eval.py`)

- **Global accuracy**: nearest-prototype classification on the test set using one client's encoder + global prototypes
- **Few-shot accuracy**: build prototypes from k support samples, apply rectification, evaluate on remaining test data
- **Final evaluation**: full confusion matrix and per-class classification report

## Key Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `n_way` | 15 | Classes per episode |
| `shot_choices` | [5, 10] | Support set size (randomly chosen per episode) |
| `query_per_class` | 15 | Query samples per class per episode |
| `episodes_per_round` | 200 | Episodes per client per round |
| `focal_gamma` | 2.0 | Focal loss focusing parameter |
| `logit_adjust_tau` | 1.0 | Logit adjustment strength |
| `global_proto_reg` | 0.5 | Weight for global prototype regularization |
| `separation_margin` | 1.5 | Minimum desired distance between prototypes |
| `proto_temperature` | 0.3 | Initial learnable temperature for distance scaling |
| `prototype_momentum` | 0.6 | Server-side EMA momentum for prototype updates |
| `client_fraction` | 0.7 | Fraction of clients selected per round |

## Dataset

[CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) — 15 classes of network traffic:

- BENIGN
- DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest
- DDoS
- PortScan
- FTP-Patator, SSH-Patator
- Bot
- Web Attack Brute Force, Web Attack XSS, Web Attack Sql Injection
- Infiltration
- Heartbleed

78 network flow features extracted by CICFlowMeter.

## License

MIT
