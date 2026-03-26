"""Federated Prototypical Networks — prototype-only communication."""

import os
import random
from typing import Dict, List

import numpy as np
import torch

from .client import ClientTrainer
from .config import Config
from .data import load_clients, load_test_set
from .eval import evaluate_global_accuracy, few_shot_accuracy, final_evaluation
from .model import TabularEncoder
from .plotting import plot_training_curves
from .server import Server


def run_federated_training(cfg: Config, seed: int = 42) -> Dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    clients_data, label_to_id, id_to_label, pipeline = load_clients(cfg.data, cfg.episodic)
    if not clients_data:
        raise ValueError("No clients available after filtering")

    input_dim = clients_data[0].features.shape[1]
    device = torch.device(cfg.client.device)

    server = Server(cfg, label_names=id_to_label)
    test_set = load_test_set(cfg.data, pipeline).to_device(device)

    print(f"\nClasses: {len(label_to_id)}")
    print(f"Clients: {len(clients_data)}")
    print(f"Feature dim: {input_dim}")

    # Create persistent client trainers (each with their own encoder)
    trainers = {
        cd.client_id: ClientTrainer(cd, cfg, device, seed)
        for cd in clients_data
    }

    history: List[Dict] = []
    best_macro = 0.0
    total_rounds = cfg.server.rounds
    save_dir = "protonets_runs"

    for rnd in range(1, total_rounds + 1):
        print(f"\n{'='*60}")
        print(f"Round {rnd}/{total_rounds}")
        print(f"{'='*60}")

        selected = server.select_clients(clients_data)
        proto_payloads = []
        round_losses = []

        for ci, client_data in enumerate(selected):
            cid = client_data.client_id
            trainer = trainers[cid]
            print(f"  Client {ci+1}/{len(selected)} [{cid}]", end=" ")

            proto, counts, stats = trainer.run_round(
                global_prototypes=server.global_prototypes,
                current_round=rnd,
                total_rounds=total_rounds,
            )
            proto_payloads.append((proto, counts))
            round_losses.append(stats["loss"])
            print(f"loss={stats['loss']:.4f}  sep={stats['sep_loss']:.4f}  "
                  f"compact={stats['compact_loss']:.4f}  reg={stats['global_reg']:.4f}  "
                  f"lr={stats['lr']:.2e}")

        # Server aggregates prototypes (no encoder aggregation)
        server.aggregate_prototypes(proto_payloads)
        server.optimize_prototypes()

        avg_loss = float(np.mean(round_losses)) if round_losses else 0.0

        # Evaluation — pick the first client's encoder for global eval
        # (in FedProto each client has a different encoder; we evaluate with each)
        if rnd % cfg.eval.few_shot_support[0] == 0 or rnd == 1 or rnd == total_rounds:
            # Use the trainer that participated most recently for eval
            # (In practice you'd evaluate per-client; here we pick one for tracking)
            eval_trainer = trainers[selected[0].client_id]
            eval_encoder = eval_trainer.encoder

            if server.global_prototypes:
                global_metrics = evaluate_global_accuracy(
                    eval_encoder, server.global_prototypes, test_set)
                fs5 = few_shot_accuracy(
                    eval_encoder, test_set, support_shot=5, seed=seed + rnd)
            else:
                global_metrics = {"accuracy": 0.0, "macro_accuracy": 0.0, "per_class_accuracy": {}}
                fs5 = {"macro_accuracy": 0.0, "per_class_accuracy": {}}

            history.append({
                "round": rnd,
                "train_loss": avg_loss,
                "global_accuracy": global_metrics,
                "few_shot_5": fs5,
            })

            macro = global_metrics["macro_accuracy"]
            print(f"Round {rnd}: loss={avg_loss:.4f}, "
                  f"acc={global_metrics['accuracy']:.4f}, "
                  f"macro={macro:.4f}, "
                  f"5-shot={fs5['macro_accuracy']:.4f}")

            if macro > best_macro:
                best_macro = macro
                os.makedirs(save_dir, exist_ok=True)
                ckpt = {
                    "encoder_state_dict": eval_encoder.state_dict(),
                    "global_prototypes": {k: v.cpu() for k, v in server.global_prototypes.items()},
                    "label_to_id": label_to_id,
                    "id_to_label": id_to_label,
                    "input_dim": input_dim,
                    "round": rnd,
                    "macro_accuracy": macro,
                }
                ckpt_path = os.path.join(save_dir, "best_checkpoint.pt")
                torch.save(ckpt, ckpt_path)
                pipeline.save(os.path.join(save_dir, "pipeline.pkl"))
                print(f"  New best macro={macro:.4f} -> saved {ckpt_path}")
        else:
            history.append({"round": rnd, "train_loss": avg_loss})

    # Plot training curves
    try:
        plot_training_curves(history, save_dir=save_dir)
    except Exception as e:
        print(f"Warning: could not save plots: {e}")

    # Final evaluation with best checkpoint
    best_ckpt_path = os.path.join(save_dir, "best_checkpoint.pt")
    if os.path.exists(best_ckpt_path):
        try:
            ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            best_encoder = TabularEncoder(
                input_dim, dropout=cfg.client.dropout,
                init_temperature=cfg.episodic.proto_temperature,
            ).to(device)
            best_encoder.load_state_dict(ckpt["encoder_state_dict"])
            best_protos = {k: v.to(device) for k, v in ckpt["global_prototypes"].items()}

            final_evaluation(best_encoder, best_protos, test_set,
                             save_dir=save_dir, min_eval_support=10)
        except Exception as e:
            print(f"Warning: final evaluation failed: {e}")

    print(f"\nBest macro accuracy: {best_macro:.4f}")
    return {"history": history, "best_macro": best_macro, "server_state": server.get_state()}
