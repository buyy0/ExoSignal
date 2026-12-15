"""PyTorch MLP classifier (Stage 10b): input -> 16 -> 8 -> 1 (ReLU, sigmoid via logits)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        d = n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))  # raw logit; sigmoid is folded into BCEWithLogitsLoss
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class ANNClassifier:
    hidden_dims: list[int] = field(default_factory=lambda: [16, 8])
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 15
    weight_decay: float = 1e-4
    seed: int = 42
    model: MLP | None = field(default=None, init=False)
    history: dict[str, list[float]] = field(default_factory=dict, init=False)
    best_epoch: int = field(default=-1, init=False)

    def fit(self, X, y, X_val, y_val) -> "ANNClassifier":
        set_seed(self.seed)
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        Xv = torch.tensor(X_val, dtype=torch.float32)
        yv = torch.tensor(y_val, dtype=torch.float32)
        self.model = MLP(X.shape[1], self.hidden_dims)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        gen = torch.Generator().manual_seed(self.seed)
        self.history = {"train_loss": [], "val_loss": []}
        best, best_state, bad = float("inf"), None, 0
        for epoch in range(self.max_epochs):
            self.model.train()
            perm = torch.randperm(len(Xt), generator=gen)
            tot = 0.0
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                tot += float(loss) * len(idx)
            self.model.eval()
            with torch.no_grad():
                vl = float(loss_fn(self.model(Xv), yv))
            self.history["train_loss"].append(tot / len(Xt))
            self.history["val_loss"].append(vl)
            if vl < best - 1e-5:
                best, best_state, bad, self.best_epoch = vl, copy.deepcopy(self.model.state_dict()), 0, epoch
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict_proba(self, X) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(self.model(torch.tensor(X, dtype=torch.float32))).numpy().astype(float)
