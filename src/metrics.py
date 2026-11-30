"""Evaluation metrics for ocean current vector forecasting (U, V, speed, angle)."""

from typing import Dict, List, Tuple
import numpy as np


def _vector_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, resultant speed MAE, and mean angular error (degrees)."""
    u_true, v_true = y_true[..., 0], y_true[..., 1]
    u_pred, v_pred = y_pred[..., 0], y_pred[..., 1]

    mae_u = float(np.mean(np.abs(u_true - u_pred)))
    rmse_u = float(np.sqrt(np.mean((u_true - u_pred) ** 2)))
    mae_v = float(np.mean(np.abs(v_true - v_pred)))
    rmse_v = float(np.sqrt(np.mean((v_true - v_pred) ** 2)))

    mae_uv = 0.5 * (mae_u + mae_v)
    rmse_uv = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    speed_true = np.sqrt(u_true ** 2 + v_true ** 2)
    speed_pred = np.sqrt(u_pred ** 2 + v_pred ** 2)
    mae_speed = float(np.mean(np.abs(speed_true - speed_pred)))

    # Signed angle between 2D vectors via atan2(cross, dot), converted to [0, 180] deg
    dot = u_true * u_pred + v_true * v_pred
    cross = u_true * v_pred - v_true * u_pred
    angle_rad = np.abs(np.arctan2(cross, dot))
    mean_angle_deg = float(np.mean(np.degrees(angle_rad)))

    return {
        "MAE_u": mae_u,
        "RMSE_u": rmse_u,
        "MAE_v": mae_v,
        "RMSE_v": rmse_v,
        "MAE_uv": mae_uv,
        "RMSE_uv": rmse_uv,
        "MAE_speed": mae_speed,
        "Mean_Angle_deg": mean_angle_deg,
    }


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Return overall metrics dict and per-horizon (+1h..+6h) metrics list."""
    overall = {"model": model_name, **_vector_metrics(y_true, y_pred)}

    per_horizon: List[Dict[str, float]] = []
    pred_len = y_true.shape[1]
    for h in range(pred_len):
        h_metrics = _vector_metrics(y_true[:, h, :], y_pred[:, h, :])
        per_horizon.append({"model": model_name, "horizon_h": h + 1, **h_metrics})

    return overall, per_horizon
