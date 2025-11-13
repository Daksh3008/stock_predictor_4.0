"""
src/pipeline/train_model.py

CLI script for training the multivariate LSTM + Attention model.
"""

import os
import sys
import argparse
import yaml
from src.train.experiment_runner import run_experiment

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "config", "default.yaml")


def load_config(path=CONFIG_PATH):
    """Load YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train the LSTM + Attention Price Model")
    parser.add_argument("--epochs", type=int, help="Number of epochs")
    parser.add_argument("--seq_len", type=int, help="Sequence length")
    parser.add_argument("--pred_horizon", type=int, help="Prediction horizon")
    parser.add_argument("--lr", type=float, help="Learning rate")
    args = parser.parse_args()

    cfg = load_config()

    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    exp_cfg = cfg.get("experiment", {})

    # Apply CLI overrides
    if args.epochs:
        train_cfg["epochs"] = args.epochs
    if args.seq_len:
        model_cfg["seq_len"] = args.seq_len
    if args.pred_horizon:
        model_cfg["pred_horizon"] = args.pred_horizon
    if args.lr:
        train_cfg["lr"] = args.lr

    print("=" * 80)
    print("📈 Starting Deepak Nitrite LSTM + Attention Training")
    print("=" * 80)
    print(f"Sequence Length : {model_cfg['seq_len']}")
    print(f"Prediction Days : {model_cfg['pred_horizon']}")
    print(f"Epochs          : {train_cfg['epochs']}")
    print(f"Batch Size      : {train_cfg['batch_size']}")
    print(f"Learning Rate   : {train_cfg['lr']}")
    print("Saving models to:", exp_cfg["save_dir"])
    print("-" * 80)

    try:
        result = run_experiment(
            processed_csv=os.path.join(cfg["data"]["processed_dir"], "feature_matrix.csv"),
            seq_len=model_cfg["seq_len"],
            pred_horizon=model_cfg["pred_horizon"],
            hidden=model_cfg.get("hidden_dim", 128),
            layers=model_cfg.get("num_layers", 2),
            dropout=model_cfg.get("dropout", 0.2),
            bidirectional=model_cfg.get("bidirectional", False),
            epochs=train_cfg["epochs"],
            batch=train_cfg["batch_size"],
            lr=train_cfg["lr"],
            save_dir=exp_cfg["save_dir"]
        )

        print("\n✅ Training completed successfully!")
        print("📊 Metrics Summary:")
        for k, v in result["metrics"].items():
            print(f"   {k:25s}: {v:.6f}")
        print("📜 Correlation Report:", result["report"])
        print("💾 Model Checkpoint  :", result["checkpoint"])
        print("=" * 80)

    except Exception as e:
        print("❌ Training failed:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
