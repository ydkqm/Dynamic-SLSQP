"""Fold-local trainable MLP for concatenated frozen seed representations.

The five 128-dimensional features must come from independently trained models
of the same outer fold. The head is fit only using that fold's training rows.
Its fixed epoch count is specified before evaluation on held-out data.
"""
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ConcatMLP(nn.Module):
    def __init__(self, input_dim=640, hidden_dims=(256, 128)):
        super().__init__()
        h1, h2 = hidden_dims
        if input_dim != 640 or min(h1, h2) <= 0:
            raise ValueError('Expected 640 input features and positive hidden dimensions')
        self.network = nn.Sequential(
            nn.Linear(input_dim, h1), nn.BatchNorm1d(h1), nn.GELU(),
            nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.GELU(),
            nn.Linear(h2, 1),
        )

    def forward(self, features):
        return self.network(features).squeeze(-1)


def _matrix(features):
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 640 or not np.isfinite(arr).all():
        raise ValueError('Expected finite feature matrix of shape (n_samples, 640)')
    return arr


def fit_head(x, y, seed, device, epochs=50, batch_size=64,
             learning_rate=3e-4, weight_decay=1e-2):
    x = _matrix(x)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(x) != len(y) or len(y) < 2 or not np.isfinite(y).all():
        raise ValueError('Expected at least two finite training targets aligned with x')
    if epochs < 1 or batch_size < 2 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError('Invalid MLP training configuration')
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    device = torch.device(device)
    head = ConcatMLP().to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    x_tensor, y_tensor = torch.from_numpy(x), torch.from_numpy(y)
    generator = torch.Generator().manual_seed(int(seed))
    for _ in range(epochs):
        head.train()
        order = torch.randperm(len(y), generator=generator)
        chunks = list(order.split(batch_size))
        if len(chunks) > 1 and len(chunks[-1]) == 1:
            chunks[-2] = torch.cat((chunks[-2], chunks[-1]))
            chunks.pop()
        for idx in chunks:
            xb, yb = x_tensor[idx].to(device), y_tensor[idx].to(device)
            optim.zero_grad(set_to_none=True)
            residual = head(xb) - yb
            loss = torch.mean(residual + F.softplus(-2.0 * residual) - np.log(2.0))
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss while training 640-dimensional MLP')
            loss.backward()
            optim.step()
    head.eval()
    return head


def predict_head(head, x, transformer, device, batch_size=64):
    x = _matrix(x)
    if len(x) == 0 or batch_size < 1:
        raise ValueError('Prediction set must be nonempty and batch_size positive')
    head.eval()
    result = []
    with torch.inference_mode():
        for i in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[i:i + batch_size]).to(device)
            result.append(head(batch).cpu().numpy())
    transformed = np.concatenate(result).reshape(-1, 1)
    prediction = np.asarray(transformer.inverse_transform(transformed), dtype=np.float64).ravel()
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Non-finite inverse-transformed 640-dimensional MLP prediction')
    return prediction
