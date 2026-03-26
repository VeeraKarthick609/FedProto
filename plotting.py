import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_curves(history: List[Dict], save_dir: str = "protonets_runs") -> List[str]:
    os.makedirs(save_dir, exist_ok=True)
    saved = []

    rounds = [h["round"] for h in history]
    losses = [h["train_loss"] for h in history]

    # Loss curve
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rounds, losses, marker="o", linewidth=2, color="#2196F3", markersize=3)
    ax.set_xlabel("Round")
    ax.set_ylabel("Train Loss")
    ax.set_title("Training Loss per Round")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(save_dir, "train_loss.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # Accuracy curves
    eval_entries = [h for h in history if "global_accuracy" in h]
    if eval_entries:
        eval_rounds = [h["round"] for h in eval_entries]
        acc = [h["global_accuracy"]["accuracy"] for h in eval_entries]
        macro = [h["global_accuracy"]["macro_accuracy"] for h in eval_entries]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(eval_rounds, acc, marker="s", linewidth=2, color="#4CAF50", label="Accuracy", markersize=4)
        ax.plot(eval_rounds, macro, marker="^", linewidth=2, color="#FF9800", label="Macro Accuracy", markersize=4)
        ax.set_xlabel("Round")
        ax.set_ylabel("Accuracy")
        ax.set_title("Evaluation Accuracy per Round")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        path = os.path.join(save_dir, "eval_accuracy.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    # Few-shot curve
    fs_entries = [h for h in history if "few_shot_5" in h]
    if fs_entries:
        fs_rounds = [h["round"] for h in fs_entries]
        fs5 = [h["few_shot_5"]["macro_accuracy"] for h in fs_entries]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(fs_rounds, fs5, marker="D", linewidth=2, color="#9C27B0", label="5-shot Macro Acc", markersize=4)
        ax.set_xlabel("Round")
        ax.set_ylabel("Macro Accuracy")
        ax.set_title("Few-Shot Accuracy per Round")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        path = os.path.join(save_dir, "few_shot_accuracy.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    return saved
