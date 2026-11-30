"""Training and evaluation benchmark: Persistence vs LSTM vs PatchTST."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import prepare_datasets
from metrics import evaluate_predictions
from models import LSTMForecaster, PatchTSTForecaster

RESULTS_DIR = Path("results")
CKPT_DIR = RESULTS_DIR / "checkpoints"


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def inverse_scale_uv(scaled_uv: np.ndarray, scaler) -> np.ndarray:
    """Convert normalized (utotal, vtotal) predictions back to m/s."""
    mean_uv = scaler.mean_[:2]
    scale_uv = scaler.scale_[:2]
    return scaled_uv * scale_uv + mean_uv


def train_one_model(
    exp_name: str,
    model_type: str,
    feature_set: str,
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 10,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, List[float]]]:
    """Train LSTM or PatchTST and return (y_true_raw, y_pred_raw, history)."""
    data = prepare_datasets(feature_set=feature_set)
    in_features = len(data.feature_names)

    train_loader = DataLoader(data.train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(data.val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(data.test_ds, batch_size=batch_size, shuffle=False)

    if model_type == "lstm":
        model = LSTMForecaster(in_features=in_features).to(device)
    elif model_type == "patchtst":
        model = PatchTSTForecaster(in_features=in_features).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== [{exp_name}] model={model_type} | features={data.feature_names} | params={n_params:,} ===")

    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{exp_name}.pt"

    best_val = float("inf")
    wait = 0
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(criterion(model(xb), yb).item())

        tr_loss = float(np.mean(train_losses))
        va_loss = float(np.mean(val_losses))
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        scheduler.step(va_loss)

        if va_loss < best_val:
            best_val = va_loss
            wait = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1

        if epoch % 10 == 0 or epoch == 1 or wait == 0:
            print(f"Epoch {epoch:02d}/{epochs} | train_loss={tr_loss:.5f} | val_loss={va_loss:.5f} | best={best_val:.5f}")

        if wait >= patience:
            print(f"[{exp_name}] Early stopping at epoch {epoch}.")
            break

    # Load best weights and evaluate on test set
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    preds_scaled = []
    with torch.no_grad():
        for xb, _ in test_loader:
            preds_scaled.append(model(xb.to(device)).cpu().numpy())

    y_pred_scaled = np.concatenate(preds_scaled, axis=0)
    y_pred_raw = inverse_scale_uv(y_pred_scaled, data.scaler)
    y_true_raw = data.test_ds.Y_raw
    return y_true_raw, y_pred_raw, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate ocean current forecasting models.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    overall_rows = []
    horizon_rows = []
    histories = {}
    saved_preds = {}

    # 1. Persistence baseline
    ref_data = prepare_datasets(feature_set="currents_only")
    y_true_ref = ref_data.test_ds.Y_raw
    y_persist = np.repeat(ref_data.test_ds.last_uv_raw[:, None, :], repeats=6, axis=1)
    ov, hz = evaluate_predictions("Persistence", y_true_ref, y_persist)
    overall_rows.append(ov)
    horizon_rows.extend(hz)
    saved_preds["y_true"] = y_true_ref
    saved_preds["test_times"] = ref_data.test_times.astype(str)
    saved_preds["Persistence"] = y_persist

    # 2. Neural experiments (LSTM vs PatchTST, with and without wind)
    experiments = [
        ("LSTM (currents)", "lstm", "currents_only"),
        ("LSTM (currents + wind)", "lstm", "currents_wind"),
        ("PatchTST (currents)", "patchtst", "currents_only"),
        ("PatchTST (currents + wind)", "patchtst", "currents_wind"),
    ]

    for exp_name, m_type, f_set in experiments:
        y_true, y_pred, hist = train_one_model(
            exp_name=exp_name,
            model_type=m_type,
            feature_set=f_set,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
        )
        ov, hz = evaluate_predictions(exp_name, y_true, y_pred)
        overall_rows.append(ov)
        horizon_rows.extend(hz)
        histories[exp_name] = hist
        saved_preds[exp_name] = y_pred

    df_overall = pd.DataFrame(overall_rows)
    df_horizon = pd.DataFrame(horizon_rows)
    df_overall.to_csv(RESULTS_DIR / "metrics_overall.csv", index=False)
    df_horizon.to_csv(RESULTS_DIR / "metrics_by_horizon.csv", index=False)

    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(histories, f, indent=2)
    np.savez(RESULTS_DIR / "test_predictions.npz", **saved_preds)

    print("\n=== OVERALL TEST RESULTS ===")
    print(df_overall.to_string(index=False))


if __name__ == "__main__":
    main()
