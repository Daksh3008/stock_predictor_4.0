# src/models/lstm_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class AttentionLayer(nn.Module):
    """
    Simple attention mechanism over LSTM hidden states.
    Input: H (batch, seq_len, hidden)
    Output: context (batch, hidden), attn_weights (batch, seq_len)
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # H: (B, T, H)
        # compute unnormalized scores
        scores = self.score(H).squeeze(-1)  # (B, T)
        weights = torch.softmax(scores, dim=-1)  # (B, T)
        # context vector
        context = torch.bmm(weights.unsqueeze(1), H).squeeze(1)  # (B, H)
        return context, weights


class LSTMForecast(nn.Module):
    """
    Multivariate LSTM with attention and a small MLP head for regression.
    Expects input shape: (batch, seq_len, num_features)
    Returns scalar prediction per batch element.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )

        attn_dim = hidden_dim * self.num_directions
        self.attention = AttentionLayer(attn_dim)

        # small head
        self.head = nn.Sequential(
            nn.Linear(attn_dim, attn_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(attn_dim // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        x: (batch, seq_len, input_dim)
        returns: (batch) predicted scalar, attn_weights (batch, seq_len)
        """
        # LSTM
        out, _ = self.lstm(x)  # out: (batch, seq_len, hidden * directions)
        # attention
        context, attn_weights = self.attention(out)  # context: (batch, hidden*dir)
        # head
        y = self.head(context).squeeze(-1)  # (batch)
        return y, attn_weights
