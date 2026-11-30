"""Neural network architectures: LSTM baseline and PatchTST Transformer."""

import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    """Stacked LSTM baseline for multi-horizon (U, V) current forecasting."""

    def __init__(
        self,
        in_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        pred_len: int = 6,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, pred_len * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        pred = self.head(out[:, -1, :])
        return pred.view(-1, self.pred_len, 2)


class PatchTSTForecaster(nn.Module):
    """Patch-based Time Series Transformer (PatchTST) for multivariate ocean currents.

    Groups the input sequence into continuous temporal patches (e.g., 6h blocks),
    encodes each channel with a shared TransformerEncoder, and projects all channel
    representations to the 6-hour (utotal, vtotal) forecast.
    """

    def __init__(
        self,
        in_features: int,
        seq_len: int = 72,
        pred_len: int = 6,
        patch_len: int = 6,
        stride: int = 6,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        if (seq_len - patch_len) % stride != 0:
            raise ValueError("seq_len - patch_len must be divisible by stride")

        self.in_features = in_features
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.num_patches = (seq_len - patch_len) // stride + 1

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        self.embed_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features * self.num_patches * d_model, pred_len * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, C) -> (B, C, seq_len)
        b, _, c = x.shape
        x_ch = x.transpose(1, 2)
        # Unfold into patches: (B, C, num_patches, patch_len)
        patches = x_ch.unfold(dimension=2, size=self.patch_len, step=self.stride)
        # Merge batch & channel for shared TransformerEncoder: (B*C, num_patches, patch_len)
        patches = patches.reshape(b * c, self.num_patches, self.patch_len)

        z = self.patch_embed(patches) + self.pos_embed
        z = self.embed_drop(z)
        z = self.encoder(z)
        z = self.norm(z)

        # Restore channels and project to multi-horizon (U, V)
        z = z.reshape(b, c * self.num_patches * z.shape[-1])
        pred = self.head(z)
        return pred.view(b, self.pred_len, 2)
