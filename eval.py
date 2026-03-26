import os
from typing import Dict, List

import numpy as np
import torch

from .data import TabularDataset
from .model import euclidean_dist


def _batch_iter(features: torch.Tensor, labels: torch.Tensor, batch_size: int = 1024):
    n = features.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        yield features[start:end], labels[start:end]


def evaluate_global_accuracy(
    encoder: torch.nn.Module,
    prototypes: Dict[int, torch.Tensor],
    dataset: TabularDataset,
    batch_size: int = 1024,
) -> Dict:
    """Evaluate accuracy using nearest-prototype classification."""
    encoder.eval()
    proto_items = sorted(prototypes.items())
    proto_labels = [c for c, _ in proto_items]
    proto_stack = torch.stack([p for _, p in proto_items]).to(next(encoder.parameters()).device)
    device = proto_stack.device

    proto_set = set(proto_labels)
    mask = torch.tensor([int(lbl) in proto_set for lbl in dataset.labels.tolist()])
    features = dataset.features[mask]
    labels = dataset.labels[mask]

    per_class_correct = {c: 0 for c in proto_labels}
    per_class_total = {c: 0 for c in proto_labels}

    with torch.no_grad():
        for x_batch, y_batch in _batch_iter(features.to(device), labels.to(device), batch_size):
            emb = encoder(x_batch)
            dists = euclidean_dist(emb, proto_stack)
            preds = torch.argmin(dists, dim=1)
            pred_labels = torch.tensor([proto_labels[i] for i in preds.cpu().tolist()], device=device)

            for c in proto_labels:
                cmask = y_batch == c
                per_class_total[c] += int(cmask.sum().item())
                per_class_correct[c] += int(((pred_labels == c) & cmask).sum().item())

    total = sum(per_class_total.values())
    correct = sum(per_class_correct.values())
    acc = correct / max(total, 1)
    per_class_acc = {c: per_class_correct[c] / max(per_class_total[c], 1) for c in proto_labels}
    macro = np.mean(list(per_class_acc.values())) if per_class_acc else 0.0

    return {
        "accuracy": acc,
        "macro_accuracy": macro,
        "per_class_accuracy": {dataset.label_names.get(c, f"class_{c}"): v
                                for c, v in per_class_acc.items()},
    }


def few_shot_accuracy(
    encoder: torch.nn.Module,
    dataset: TabularDataset,
    support_shot: int = 5,
    seed: int = 0,
    batch_size: int = 1024,
) -> Dict:
    """Few-shot evaluation with prototype rectification."""
    encoder.eval()
    rng = np.random.default_rng(seed)
    device = next(encoder.parameters()).device

    class_indices = {}
    for c in torch.unique(dataset.labels):
        idx = torch.nonzero(dataset.labels == c, as_tuple=False).squeeze(1).cpu().numpy()
        if len(idx) > support_shot:
            rng.shuffle(idx)
            class_indices[int(c.item())] = idx

    if not class_indices:
        return {"macro_accuracy": 0.0, "per_class_accuracy": {}}

    support_idx = []
    for _, idx in class_indices.items():
        support_idx.extend(idx[:support_shot].tolist())

    mask = torch.zeros(len(dataset.labels), dtype=torch.bool)
    mask[support_idx] = True
    support_features = dataset.features[mask].to(device)
    support_labels = dataset.labels[mask].to(device)
    query_features = dataset.features[~mask].to(device)
    query_labels = dataset.labels[~mask].to(device)

    with torch.no_grad():
        support_emb = encoder(support_features)
        prototypes = {}
        for c in torch.unique(support_labels):
            prototypes[int(c.item())] = support_emb[support_labels == c].mean(dim=0)

    with torch.no_grad():
        query_emb_parts = []
        for x_batch, _ in _batch_iter(query_features, query_labels, batch_size):
            query_emb_parts.append(encoder(x_batch.to(device)))
        all_query_emb = torch.cat(query_emb_parts)

        shift = 0.5 * (all_query_emb.mean(dim=0) - support_emb.mean(dim=0))
        for c in prototypes:
            prototypes[c] = prototypes[c] + shift

    proto_items = sorted(prototypes.items())
    proto_labels = [c for c, _ in proto_items]
    proto_stack = torch.stack([p for _, p in proto_items]).to(device)

    per_class_correct = {c: 0 for c in proto_labels}
    per_class_total = {c: 0 for c in proto_labels}

    with torch.no_grad():
        n_query = all_query_emb.size(0)
        for start in range(0, n_query, batch_size):
            end = min(start + batch_size, n_query)
            emb = all_query_emb[start:end]
            y_batch = query_labels[start:end]

            dists = euclidean_dist(emb, proto_stack)
            preds = torch.argmin(dists, dim=1)
            pred_labels = torch.tensor([proto_labels[i] for i in preds.cpu().tolist()], device=device)

            for c in proto_labels:
                m = y_batch == c
                per_class_total[c] += int(m.sum().item())
                per_class_correct[c] += int(((pred_labels == c) & m).sum().item())

    per_class_acc = {c: per_class_correct[c] / max(per_class_total[c], 1) for c in proto_labels}
    macro = np.mean(list(per_class_acc.values())) if per_class_acc else 0.0

    return {
        "macro_accuracy": macro,
        "per_class_accuracy": {dataset.label_names.get(c, f"class_{c}"): v
                                for c, v in per_class_acc.items()},
    }


def final_evaluation(
    encoder: torch.nn.Module,
    prototypes: Dict[int, torch.Tensor],
    dataset: TabularDataset,
    save_dir: str = "protonets_runs",
    min_eval_support: int = 10,
    batch_size: int = 1024,
) -> Dict:
    """Full test-set evaluation: confusion matrix + classification report."""
    from sklearn.metrics import confusion_matrix, classification_report
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    encoder.eval()
    proto_items = sorted(prototypes.items())
    proto_labels = [c for c, _ in proto_items]
    proto_stack = torch.stack([p for _, p in proto_items]).to(next(encoder.parameters()).device)
    device = proto_stack.device

    proto_set = set(proto_labels)
    mask = torch.tensor([int(lbl) in proto_set for lbl in dataset.labels.tolist()])
    features = dataset.features[mask]
    labels = dataset.labels[mask]

    all_preds: List[int] = []
    all_true: List[int] = []

    with torch.no_grad():
        for x_batch, y_batch in _batch_iter(features.to(device), labels.to(device), batch_size):
            emb = encoder(x_batch)
            dists = euclidean_dist(emb, proto_stack)
            preds = torch.argmin(dists, dim=1)
            pred_labels = torch.tensor([proto_labels[i] for i in preds.cpu().tolist()], device=device)
            all_preds.extend(pred_labels.cpu().tolist())
            all_true.extend(y_batch.cpu().tolist())

    all_preds_arr = np.array(all_preds, dtype=int)
    all_true_arr = np.array(all_true, dtype=int)

    unique_ids = sorted(set(all_true_arr.tolist()) | set(all_preds_arr.tolist()))
    label_names = dataset.label_names
    class_names = [label_names.get(c, f"class_{c}") for c in unique_ids]

    report = classification_report(all_true_arr, all_preds_arr, labels=unique_ids,
                                   target_names=class_names, digits=4, zero_division=0)
    cm = confusion_matrix(all_true_arr, all_preds_arr, labels=unique_ids)
    accuracy = float((all_preds_arr == all_true_arr).sum()) / max(len(all_true_arr), 1)

    # Filtered report
    class_support = {c: int((all_true_arr == c).sum()) for c in unique_ids}
    filtered_ids = [c for c in unique_ids if class_support[c] >= min_eval_support]
    filtered_names = [label_names.get(c, f"class_{c}") for c in filtered_ids]
    filtered_report = classification_report(
        all_true_arr, all_preds_arr, labels=filtered_ids,
        target_names=filtered_names, digits=4, zero_division=0)

    print(f"\n{'='*70}")
    print("FINAL EVALUATION")
    print(f"{'='*70}")
    print(report)
    print(f"\n--- Filtered (support >= {min_eval_support}) ---")
    print(filtered_report)
    print(f"Overall Accuracy: {accuracy:.4f}")
    print(f"{'='*70}\n")

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "classification_report.txt"), "w") as f:
        f.write(report)
        f.write(f"\nOverall Accuracy: {accuracy:.4f}\n")

    fig, ax = plt.subplots(figsize=(max(12, len(class_names) * 0.8),
                                     max(10, len(class_names) * 0.7)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    thresh = cm.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm[i, j]
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center", fontsize=6,
                        color="white" if val > thresh else "black")

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"classification_report": report, "confusion_matrix": cm,
            "class_names": class_names, "accuracy": accuracy}
