"""Chronological dataset splitting, leak-free scaling, and sliding window creation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset

FEATURE_SETS: Dict[str, List[str]] = {
    "currents_only": ["utotal", "vtotal"],
    "currents_wind": ["utotal", "vtotal", "u10", "v10"],
    "currents_wind_env": ["utotal", "vtotal", "u10", "v10", "msl", "sst"],
}


class TimeSeriesWindowDataset(Dataset):
    """Sliding-window dataset returning (X_scaled, Y_scaled, last_uv_raw)."""

    def __init__(self, data_scaled: np.ndarray, data_raw_uv: np.ndarray, seq_len: int = 72, pred_len: int = 6):
        self.seq_len = seq_len
        self.pred_len = pred_len
        n_samples = len(data_scaled) - seq_len - pred_len + 1
        if n_samples <= 0:
            raise ValueError(f"Not enough rows ({len(data_scaled)}) for seq_len={seq_len}, pred_len={pred_len}")

        self.X = np.empty((n_samples, seq_len, data_scaled.shape[1]), dtype=np.float32)
        self.Y_scaled = np.empty((n_samples, pred_len, 2), dtype=np.float32)
        self.Y_raw = np.empty((n_samples, pred_len, 2), dtype=np.float32)
        self.last_uv_raw = np.empty((n_samples, 2), dtype=np.float32)

        for i in range(n_samples):
            end_in = i + seq_len
            end_out = end_in + pred_len
            self.X[i] = data_scaled[i:end_in]
            self.Y_scaled[i] = data_scaled[end_in:end_out, :2]
            self.Y_raw[i] = data_raw_uv[end_in:end_out]
            self.last_uv_raw[i] = data_raw_uv[end_in - 1]

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.Y_scaled[idx])


@dataclass
class PreparedData:
    train_ds: TimeSeriesWindowDataset
    val_ds: TimeSeriesWindowDataset
    test_ds: TimeSeriesWindowDataset
    scaler: StandardScaler
    test_times: np.ndarray
    feature_names: List[str]


def prepare_datasets(
    csv_path: Path = Path("data/processed/merged_rn_2023_2026.csv"),
    feature_set: str = "currents_wind",
    seq_len: int = 72,
    pred_len: int = 6,
) -> PreparedData:
    """Load merged CSV, split chronologically (70/15/15), and fit scaler on train only."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Choose from {list(FEATURE_SETS.keys())}")

    cols = FEATURE_SETS[feature_set]
    df = pd.read_csv(csv_path, parse_dates=["time"]).sort_values("time").reset_index(drop=True)

    values = df[cols].values.astype(np.float32)
    raw_uv = df[["utotal", "vtotal"]].values.astype(np.float32)
    times = df["time"].values

    n = len(df)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    train_vals, val_vals, test_vals = values[:n_train], values[n_train : n_train + n_val], values[n_train + n_val :]
    train_uv, val_uv, test_uv = raw_uv[:n_train], raw_uv[n_train : n_train + n_val], raw_uv[n_train + n_val :]

    # Fit scaler strictly on training split to prevent data leakage
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_vals)
    val_scaled = scaler.transform(val_vals)
    test_scaled = scaler.transform(test_vals)

    train_ds = TimeSeriesWindowDataset(train_scaled, train_uv, seq_len=seq_len, pred_len=pred_len)
    val_ds = TimeSeriesWindowDataset(val_scaled, val_uv, seq_len=seq_len, pred_len=pred_len)
    test_ds = TimeSeriesWindowDataset(test_scaled, test_uv, seq_len=seq_len, pred_len=pred_len)

    # Start timestamp of each test target window (+1h)
    test_start_idx = n_train + n_val + seq_len
    test_times = times[test_start_idx : test_start_idx + len(test_ds)]

    return PreparedData(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        scaler=scaler,
        test_times=test_times,
        feature_names=cols,
    )
