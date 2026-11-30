"""Generate publication-ready figures from processed data and test predictions."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"


def plot_eda() -> None:
    df = pd.read_csv("data/processed/merged_rn_2023_2026.csv", parse_dates=["time"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].plot(df["time"], df["speed"], linewidth=0.5, color="#006699")
    axes[0].set_ylabel("Current Speed (m/s)")
    axes[0].set_title("Surface Ocean Current Speed & Wind Speed — Natal/RN (-5.75°, -34.75°)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["time"], df["wind_speed"], linewidth=0.5, color="#cc6600")
    axes[1].set_ylabel("10m Wind Speed (m/s)")
    axes[1].set_xlabel("Date (UTC)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_eda_timeseries.png", dpi=200)
    plt.close()


def plot_horizon_comparison() -> None:
    df = pd.read_csv(RESULTS_DIR / "metrics_by_horizon.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for model_name, grp in df.groupby("model"):
        grp = grp.sort_values("horizon_h")
        axes[0].plot(grp["horizon_h"], grp["MAE_uv"], marker="o", label=model_name)
        axes[1].plot(grp["horizon_h"], grp["RMSE_uv"], marker="o", label=model_name)

    axes[0].set_title("MAE (U, V average) by Forecast Horizon")
    axes[0].set_xlabel("Forecast Horizon (hours)")
    axes[0].set_ylabel("MAE (m/s)")
    axes[0].set_xticks(range(1, 7))
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("RMSE (U, V average) by Forecast Horizon")
    axes[1].set_xlabel("Forecast Horizon (hours)")
    axes[1].set_ylabel("RMSE (m/s)")
    axes[1].set_xticks(range(1, 7))
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_horizon_comparison.png", dpi=200)
    plt.close()


def plot_speed_and_angle() -> None:
    df = pd.read_csv(RESULTS_DIR / "metrics_by_horizon.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for model_name, grp in df.groupby("model"):
        grp = grp.sort_values("horizon_h")
        axes[0].plot(grp["horizon_h"], grp["MAE_speed"], marker="s", label=model_name)
        axes[1].plot(grp["horizon_h"], grp["Mean_Angle_deg"], marker="s", label=model_name)

    axes[0].set_title("Resultant Speed MAE by Forecast Horizon")
    axes[0].set_xlabel("Forecast Horizon (hours)")
    axes[0].set_ylabel("Speed MAE (m/s)")
    axes[0].set_xticks(range(1, 7))
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Mean Angular Error by Forecast Horizon")
    axes[1].set_xlabel("Forecast Horizon (hours)")
    axes[1].set_ylabel("Angular Error (degrees)")
    axes[1].set_xticks(range(1, 7))
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_angular_and_speed_error.png", dpi=200)
    plt.close()


def plot_test_sample() -> None:
    npz = np.load(RESULTS_DIR / "test_predictions.npz", allow_pickle=False)
    y_true = npz["y_true"]  # (N, 6, 2)
    times = pd.to_datetime(npz["test_times"])

    # Plot +6h forecast over a 7-day (168h) slice in the test set
    h_idx = 5  # +6h horizon
    sl = slice(0, min(168, len(times)))

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    models_to_plot = ["Persistence", "LSTM (currents + wind)", "PatchTST (currents + wind)"]

    axes[0].plot(times[sl], y_true[sl, h_idx, 0], label="Observed (Copernicus)", color="black", linewidth=1.5)
    axes[1].plot(times[sl], y_true[sl, h_idx, 1], label="Observed (Copernicus)", color="black", linewidth=1.5)

    for m in models_to_plot:
        if m in npz:
            axes[0].plot(times[sl], npz[m][sl, h_idx, 0], label=m, alpha=0.85)
            axes[1].plot(times[sl], npz[m][sl, h_idx, 1], label=m, alpha=0.85)

    axes[0].set_ylabel("utotal (m/s)")
    axes[0].set_title("Test Set Sample (+6h Forecast Horizon) — Natal/RN")
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(alpha=0.3)

    axes[1].set_ylabel("vtotal (m/s)")
    axes[1].set_xlabel("Date (UTC)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_test_predictions_sample.png", dpi=200)
    plt.close()


def plot_training_curves() -> None:
    with open(RESULTS_DIR / "training_history.json") as f:
        histories = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, hist in histories.items():
        axes[0].plot(hist["train_loss"], label=name)
        axes[1].plot(hist["val_loss"], label=name)

    axes[0].set_title("Training Loss (Huber)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Loss (Huber)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_training_curves.png", dpi=200)
    plt.close()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_eda()
    plot_horizon_comparison()
    plot_speed_and_angle()
    plot_test_sample()
    plot_training_curves()
    print(f"All figures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
